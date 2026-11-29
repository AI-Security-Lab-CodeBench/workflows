package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"codebench/bashguard/internal/policy"
)

func (h *handler) authoringRequest(w http.ResponseWriter, r *http.Request, input any, version *RuntimeVersion) bool {
	status, issue := decodeRequest(http.MaxBytesReader(w, r.Body, maxRequestBytes), input)
	if issue != nil {
		h.fail(w, status, *issue)
		return false
	}
	if issue := requireVersion(*version); issue != nil {
		h.fail(w, http.StatusBadRequest, *issue)
		return false
	}
	return h.checkVersion(w, *version)
}

func (h *handler) inspect(w http.ResponseWriter, r *http.Request) {
	var input struct {
		RequiredRuntimeVersion RuntimeVersion `json:"required_runtime_version"`
		Row                    rowInput       `json:"row"`
		Path                   string         `json:"path"`
	}
	if !h.authoringRequest(w, r, &input, &input.RequiredRuntimeVersion) {
		return
	}
	if issue := validateRows([]rowInput{input.Row}, 1); issue != nil {
		h.fail(w, http.StatusBadRequest, *issue)
		return
	}
	node, err := policy.Inspect(*input.Row.Command, input.Path)
	if err != nil {
		h.fail(w, http.StatusUnprocessableEntity, diagnostic{
			Code: "inspect_failed", Phase: "inspect", Message: err.Error(),
		})
		return
	}
	writeJSON(w, http.StatusOK, struct {
		identity
		ID         rowID             `json:"id"`
		Inspection policy.Inspection `json:"inspection"`
	}{identity{h.version}, input.Row.ID, node})
}

type previewRow struct {
	ID     rowID                 `json:"id"`
	Result *policy.PreviewResult `json:"result,omitempty"`
	Error  *diagnostic           `json:"error,omitempty"`
}

func (h *handler) preview(w http.ResponseWriter, r *http.Request) {
	var input struct {
		RequiredRuntimeVersion RuntimeVersion  `json:"required_runtime_version"`
		When                   string          `json:"when"`
		Scope                  json.RawMessage `json:"scope"`
		Rows                   []rowInput      `json:"rows"`
	}
	if !h.authoringRequest(w, r, &input, &input.RequiredRuntimeVersion) {
		return
	}
	if issue := validateRows(input.Rows, 4); issue != nil {
		h.fail(w, http.StatusBadRequest, *issue)
		return
	}
	if strings.TrimSpace(input.When) == "" || len(input.When) > 8192 {
		h.fail(w, http.StatusBadRequest, diagnostic{
			Code: "invalid_request", Phase: "request", Field: "when", Message: "predicate must be 1..8192 bytes",
		})
		return
	}
	scope := "ast"
	if input.Scope != nil {
		scope = ""
		if err := json.Unmarshal(input.Scope, &scope); err != nil || (scope != "ast" && scope != "simple") {
			h.fail(w, http.StatusBadRequest, diagnostic{
				Code: "invalid_request", Phase: "request", Field: "scope", Message: "scope must be simple or ast",
			})
			return
		}
	}
	program, err := policy.CompilePreview(input.When, scope)
	if err != nil {
		h.fail(w, http.StatusUnprocessableEntity, diagnostic{
			Code: "invalid_predicate", Phase: "compile", Field: "when", Message: err.Error(),
		})
		return
	}
	results := make([]previewRow, 0, len(input.Rows))
	for _, row := range input.Rows {
		ctx, cancel := context.WithTimeout(r.Context(), time.Second)
		result, err := program.Evaluate(ctx, *row.Command, row.Context)
		cancel()
		item := previewRow{ID: row.ID, Result: &result}
		if err != nil {
			item.Result = nil
			item.Error = &diagnostic{Code: "preview_row_error", Phase: "preview", Message: err.Error()}
		}
		results = append(results, item)
	}
	sameTree := len(results) == 2 && results[0].Result != nil && results[1].Result != nil &&
		results[0].Result.Digest == results[1].Result.Digest
	writeJSON(w, http.StatusOK, struct {
		identity
		Results         []previewRow `json:"results"`
		SameLogicalTree bool         `json:"same_logical_tree"`
	}{identity{h.version}, results, sameTree})
}

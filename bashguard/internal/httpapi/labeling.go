package httpapi

import (
	"context"
	"errors"
	"net/http"
	"time"

	"codebench/bashguard/internal/analyze"
	"codebench/bashguard/internal/policy"
)

type hintRow struct {
	ID      rowID         `json:"id"`
	Status  string        `json:"status"`
	Matches []policy.Hint `json:"matches"`
}

func (h *handler) labelingHints(w http.ResponseWriter, r *http.Request) {
	batch, status, issue := decodeBatch(http.MaxBytesReader(w, r.Body, maxRequestBytes))
	if issue != nil {
		h.fail(w, status, *issue)
		return
	}
	if !h.checkVersion(w, batch.RequiredRuntimeVersion) {
		return
	}
	if issue := batch.validate(); issue != nil {
		h.fail(w, http.StatusBadRequest, *issue)
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	engine, err := policy.CompileHints(batch.Bundle)
	if err != nil {
		h.fail(w, http.StatusUnprocessableEntity, diagnostic{
			Code: "invalid_bundle", Phase: "compile", Field: "bundle", Message: err.Error(),
		})
		return
	}
	results := make([]hintRow, 0, len(batch.Rows))
	for _, row := range batch.Rows {
		rowCtx, cancelRow := context.WithTimeout(ctx, time.Second)
		matches, unsupported, err := engine.Match(rowCtx, *row.Command)
		timedOut := rowCtx.Err() != nil
		cancelRow()
		if timedOut || ctx.Err() != nil {
			h.fail(w, http.StatusServiceUnavailable, diagnostic{
				Code: "evaluation_timeout", Phase: "evaluate", Message: "hint batch did not finish",
			})
			return
		}
		outcome := hintRow{ID: row.ID, Status: "miss", Matches: matches}
		switch {
		case err != nil:
			if _, ok := errors.AsType[*analyze.Error](err); !ok {
				h.fail(w, http.StatusUnprocessableEntity, diagnostic{
					Code: "hint_evaluation_error", Phase: "evaluate", Message: err.Error(),
				})
				return
			}
			outcome.Status, outcome.Matches = "parse_error", []policy.Hint{}
		case len(matches) > 0:
			outcome.Status = "match"
		case unsupported:
			outcome.Status = "unsupported"
		}
		results = append(results, outcome)
	}
	writeJSON(w, http.StatusOK, struct {
		identity
		BundleSHA256 string    `json:"bundle_sha256"`
		Results      []hintRow `json:"results"`
	}{identity{h.version}, engine.Digest, results})
}

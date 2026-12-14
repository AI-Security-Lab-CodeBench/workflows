package policy

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"codebench/bashguard/internal/analyze"
	"github.com/google/cel-go/cel"
	celast "github.com/google/cel-go/common/ast"
	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/interpreter"
)

type Preview struct {
	compiled     compiledRule
	traceProgram cel.Program
	checked      *cel.Ast
}

type TreeRead struct {
	NodePath string `json:"node_path"`
	Field    string `json:"field"`
	Value    any    `json:"value"`
}

type Clause struct {
	Line   int    `json:"line"`
	Column int    `json:"column"`
	Result string `json:"result"`
	Path   string `json:"path,omitempty"`
}

type PreviewResult struct {
	Status         string     `json:"status"`
	Reads          []TreeRead `json:"reads"`
	Clauses        []Clause   `json:"clauses"`
	ReadsTruncated bool       `json:"reads_truncated"`
	Digest         string     `json:"-"`
}

func CompilePreview(when, scope string) (*Preview, error) {
	env, err := predicateEnv()
	if err != nil {
		return nil, err
	}
	rule := Rule{ID: "preview", Scope: scope, When: when, CaptureGuarded: true}
	compiled, checked, err := compilePredicate(env, rule)
	if err != nil {
		if ruleError, ok := err.(*RuleError); ok && strings.Contains(ruleError.Detail, "undefined field") {
			root, _ := env.CELTypeProvider().FindStructFieldNames(logicalTreeType)
			node, _ := env.CELTypeProvider().FindStructFieldNames(logicalNodeType)
			ruleError.Detail += fmt.Sprintf("\nLogicalTree fields: %s\nLogicalNode fields: %s",
				strings.Join(root, ", "), strings.Join(node, ", "))
		}
		return nil, err
	}
	// Native evaluation is authoritative: CEL-Go's state observer can affect
	// runtime cost accounting. Build the optional trace from the same checked AST.
	trace, err := predicateProgram(env, checked, cel.EvalOptions(cel.OptTrackState))
	if err != nil {
		return nil, err
	}
	return &Preview{compiled, trace, checked}, nil
}

func (p *Preview) Evaluate(ctx context.Context, command string, facts Context) (PreviewResult, error) {
	result := PreviewResult{Status: "no_match", Reads: []TreeRead{}, Clauses: []Clause{}}
	if err := facts.Validate(); err != nil {
		return result, err
	}
	doc, err := analyze.Analyze(command)
	if err != nil {
		return result, fmt.Errorf("native parser could not preview this command")
	}
	tree := doc.Logical
	if p.compiled.rule.Scope != "ast" && !doc.Eligible {
		result.Digest = logicalDigest(tree)
		return result, nil
	}
	recordReads := true
	projections := sha256.New()
	tree.Observe(func(path, name string, v any) {
		if !recordReads {
			return
		}
		if name == "optionParts" || name == "cliIs" || name == "shortBundle" || name == "taggedIs" || name == "sameArg" {
			fmt.Fprintf(projections, "%s:%v;", path, v)
		}
		if len(result.Reads) < 16 && path != "" {
			result.Reads = append(result.Reads, TreeRead{path, name, summarize(v)})
		} else {
			result.ReadsTruncated = true
		}
	})
	input := activation(doc, facts)
	value, _, err := p.compiled.program.ContextEval(ctx, input)
	switch {
	case err != nil || types.IsError(value):
		var canceled interpreter.EvalCancelledError
		if errors.As(err, &canceled) && canceled.Cause == interpreter.CostLimitExceeded {
			return result, fmt.Errorf("predicate exceeded the native CEL cost limit")
		}
		return result, fmt.Errorf("predicate evaluation failed")
	case types.IsUnknown(value):
		result.Status = "insufficient"
	case value == types.True:
		result.Status = "match"
	}

	recordReads = false
	observed, details, traceErr := p.traceProgram.ContextEval(ctx, input)
	sameDecision := observed == value || types.IsUnknown(observed) && types.IsUnknown(value)
	if traceErr == nil && sameDecision && details != nil && details.State() != nil {
		p.trace(details, &result)
	}
	result.Digest = logicalDigest(tree) + hex.EncodeToString(projections.Sum(nil))
	return result, nil
}

func (p *Preview) trace(details *cel.EvalDetails, result *PreviewResult) {
	native := p.checked.NativeRep()
	seen := make(map[[2]int]bool)
	celast.PreOrderVisit(native.Expr(), celast.NewExprVisitor(func(expr celast.Expr) {
		id := expr.ID()
		if len(result.Clauses) >= 16 || !native.GetType(id).IsExactType(cel.BoolType) ||
			(expr.Kind() != celast.CallKind && expr.Kind() != celast.SelectKind && expr.Kind() != celast.ComprehensionKind) {
			return
		}
		loc := native.SourceInfo().GetStartLocation(id)
		key := [2]int{loc.Line(), loc.Column() + 1}
		if key[0] < 1 || key[1] < 1 || seen[key] {
			return
		}
		seen[key] = true
		state := "not_evaluated"
		if observed, ok := details.State().Value(id); ok {
			switch {
			case types.IsUnknown(observed):
				state = "unknown"
			case observed == types.True || observed == types.False:
				state = fmt.Sprint(observed.Value())
			default:
				return
			}
		}
		clause := Clause{Line: key[0], Column: key[1], Result: state}
		if state != "not_evaluated" && !result.ReadsTruncated {
			clause.Path = observedPath(native, expr, result.Reads)
		}
		result.Clauses = append(result.Clauses, clause)
	}))
}

// Macro iterations reuse expression IDs. Attribute a clause to a node only
// when every recorded read of its typed field came from the same node.
func observedPath(checked *celast.AST, expr celast.Expr, reads []TreeRead) string {
	if expr.Kind() == celast.ComprehensionKind {
		expr = expr.AsComprehension().IterRange()
	}
	if expr.Kind() != celast.SelectKind {
		return ""
	}
	field := expr.AsSelect()
	receiver := checked.GetType(field.Operand().ID()).TypeName()
	if receiver != logicalTreeType && receiver != logicalNodeType {
		return ""
	}
	path := ""
	for _, read := range reads {
		if read.Field == field.FieldName() {
			if path != "" && read.NodePath != path {
				return ""
			}
			path = read.NodePath
		}
	}
	if path == "" {
		return ""
	}
	return path + "." + field.FieldName()
}

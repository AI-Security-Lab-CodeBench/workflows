package main

import (
	"encoding/json"
	"errors"
	"io"
	"slices"
	"strings"

	"codebench/bashguard/internal/analyze"
	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/traits"
)

type cliSelectors struct {
	analyze.InvocationOptions
	Selectors []string `json:"selectors"`
	Unrelated []string `json:"unrelated"`
	paths     map[string]bool
}

type operationCall struct {
	Start    int    `json:"start"`
	End      int    `json:"end"`
	Program  string `json:"program,omitempty"`
	Selector string `json:"selector,omitempty"`
}

func labelingStream(in io.Reader, out io.Writer) error {
	decoder := json.NewDecoder(in)
	var catalog map[string]cliSelectors
	if err := decoder.Decode(&catalog); err != nil || len(catalog) == 0 {
		return errors.New("labeling analysis requires a nonempty CLI catalog")
	}
	for program, syntax := range catalog {
		syntax.paths = make(map[string]bool, len(syntax.Selectors))
		for _, path := range syntax.Selectors {
			syntax.paths[path] = true
		}
		catalog[program] = syntax
	}
	env, err := cel.NewEnv(cel.Variable("prefixes", cel.ListType(cel.StringType)),
		cel.Variable("selectors", cel.MapType(cel.StringType, cel.BoolType)))
	if err != nil {
		return err
	}
	ast, issues := env.Compile(`prefixes.filter(path, path in selectors)`)
	if issues.Err() != nil {
		return issues.Err()
	}
	predicate, err := env.Program(ast, cel.CostLimit(10000))
	if err != nil {
		return err
	}
	return auditDecoded(decoder, out, func(command string) (any, error) {
		doc, err := analyze.Analyze(command)
		if err != nil {
			return analysisError(err), nil
		}
		calls := make([]operationCall, 0, len(doc.Calls))
		// Local function definitions can shadow even a literal program name.
		// Keep the row unresolved rather than assuming scope or running the shell.
		hasFunction := slices.ContainsFunc(doc.Nodes, func(node analyze.Node) bool { return node.Kind == "FuncDecl" })
		for _, call := range doc.Calls {
			match := operationCall{Start: call.Start, End: call.End}
			words := call.Words
			if !hasFunction {
				words = analyze.UnwrapInvocation(words)
				if len(words) > 0 && words[0].Static {
					match.Program = words[0].Value
				}
			}
			if syntax, found := catalog[match.Program]; found {
				matches, _, err := predicate.Eval(map[string]any{
					"prefixes":  analyze.InvocationPrefixes(words[1:], syntax.InvocationOptions),
					"selectors": syntax.paths,
				})
				if err != nil {
					return nil, errors.New("CLI catalog predicate failed")
				}
				for it := matches.(traits.Lister).Iterator(); it.HasNext() == types.True; {
					path := string(it.Next().(types.String))
					if len(path) > len(match.Selector) {
						match.Selector = path
					}
				}
				if match.Selector != "*" && slices.Contains(syntax.Unrelated, match.Selector) &&
					!hasKnownOptions(words[1:], syntax) {
					match.Selector = ""
				}
			}
			// Only registered command spellings leave the matcher; unresolved
			// rows cannot leak argv or environment values in receipts.
			if match.Selector == "" {
				match.Program = ""
			}
			calls = append(calls, match)
		}
		return struct {
			nativeAnalysis
			OperationCalls []operationCall `json:"operation_calls"`
		}{analysisFields(doc), calls}, nil
	})
}

// An exclusion needs more than a path match: a trailing option or expansion
// could ask the CLI to perform an operation outside the documented selector.
func hasKnownOptions(words []analyze.Word, syntax cliSelectors) bool {
	for len(words) > 0 {
		word := words[0]
		if !word.Static {
			return false
		}
		if word.Value == "--" {
			return true
		}
		count := 1
		if strings.HasPrefix(word.Value, "-") && word.Value != "-" {
			count = analyze.OptionLength(words, syntax.Switches, syntax.Values)
			if count == 0 {
				return false
			}
		}
		words = words[count:]
	}
	return true
}

package policy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"codebench/bashguard/internal/analyze"
	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/ext"
)

type Hint struct {
	RuleID string `json:"rule_id"`
	Family string `json:"family"`
}

type hintRule struct {
	ID     string `json:"id"`
	Family string `json:"family"`
	When   string `json:"when"`
}

type compiledHint struct {
	hint    Hint
	program cel.Program
}

type HintEngine struct {
	rules   []compiledHint
	options map[string]analyze.InvocationOptions
	args    map[string]hintArguments
	help    map[string][]string
	exact   map[string]bool
	Digest  string
}

func CompileHints(data []byte) (*HintEngine, error) {
	var bundle struct {
		Version int                                  `json:"version"`
		Options map[string]analyze.InvocationOptions `json:"options"`
		Args    map[string]hintArguments             `json:"arguments"`
		Help    map[string][]string                  `json:"help"`
		Exact   []string                             `json:"exact_invocations"`
		Rules   []hintRule                           `json:"rules"`
	}
	if len(data) > 1<<20 || !json.Valid(data) {
		return nil, fmt.Errorf("%w: expected a JSON bundle at most 1 MiB", ErrRules)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&bundle); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrRules, err)
	}
	if bundle.Version != 1 || len(bundle.Rules) == 0 || len(bundle.Rules) > 128 {
		return nil, fmt.Errorf("%w: version must be 1 with 1..128 hint rules", ErrRules)
	}
	env, err := cel.NewEnv(cel.ParserExpressionSizeLimit(8192), cel.ParserRecursionLimit(64),
		ext.NativeTypes(reflect.TypeFor[hintInvocation]()),
		cel.Variable("paths", cel.ListType(cel.StringType)),
		cel.Variable("invocations", cel.ListType(cel.ObjectType("policy.hintInvocation"))))
	if err != nil {
		return nil, err
	}
	digest := sha256.Sum256(data)
	engine := &HintEngine{
		options: bundle.Options, args: bundle.Args, help: bundle.Help, exact: map[string]bool{},
		Digest: hex.EncodeToString(digest[:]),
	}
	for _, path := range bundle.Exact {
		parts := strings.Fields(path)
		if len(parts) == 0 || !analyze.IsCLIProgram(parts[0]) || strings.Join(parts, " ") != path {
			return nil, fmt.Errorf("%w: invalid exact invocation", ErrRules)
		}
		engine.exact[path] = true
	}
	seen := make(map[string]bool)
	for _, rule := range bundle.Rules {
		if rule.ID == "" || seen[rule.ID] || !riskCodePattern.MatchString(rule.Family) {
			return nil, &RuleError{RuleID: rule.ID, Field: "rules", Detail: "expected a unique ID and canonical family"}
		}
		seen[rule.ID] = true
		compiled, _, err := compilePredicate(env, Rule{ID: rule.ID, When: rule.When})
		if err != nil {
			return nil, err
		}
		engine.rules = append(engine.rules, compiledHint{Hint{rule.ID, rule.Family}, compiled.program})
	}
	return engine, nil
}

func (e *HintEngine) Match(ctx context.Context, source string) ([]Hint, bool, error) {
	document, err := analyze.Analyze(source)
	if err != nil {
		return nil, false, err
	}
	hints := []Hint{}
	// A locally defined function can shadow a literal executable.
	if len(document.Calls) == 0 || slices.ContainsFunc(document.Nodes, func(node analyze.Node) bool {
		return node.Kind == "FuncDecl"
	}) {
		return hints, true, nil
	}
	paths := []string{}
	invocations := []hintInvocation{}
	unsupported := false
	for _, call := range document.Calls {
		words := analyze.UnwrapInvocation(call.Words)
		if len(words) == 0 || !words[0].Static {
			unsupported = true
			continue
		}
		program := words[0].Value
		args := words[1:]
		options := e.options[program]
		help := slices.Concat(e.help["*"], e.help[program])
		// Whole argv matches are opt-in. Do not equate one quoted argument
		// containing whitespace with several arguments.
		if len(e.exact) > 0 {
			var argv []string
			for _, word := range words {
				if !word.Static || word.Value == "" || strings.ContainsAny(word.Value, " \t\r\n") {
					break
				}
				argv = append(argv, word.Value)
			}
			if len(argv) == len(words) {
				if path := strings.Join(argv, " "); e.exact[path] {
					invocations = append(invocations, hintInvocation{Path: path, Flags: []string{}})
				}
			}
		}
		prefixes := analyze.InvocationPathPrefixes(args, options)
		for _, prefix := range prefixes {
			path := program + " " + prefix.Path
			local, declared := e.args[path]
			if len(help) > 0 && hintRequestsHelp(args, prefix.End, slices.Concat(options.Values, local.Values), help) {
				continue
			}
			paths = append(paths, path)
			if declared {
				if flags := hintFlags(args[prefix.End:], options, local); flags != nil {
					invocations = append(invocations, hintInvocation{Path: path, Flags: flags})
				}
			}
		}
		if len(prefixes) == 0 && len(args) > 0 && !args[0].Static {
			unsupported = true
		}
	}
	input := map[string]any{"paths": paths, "invocations": invocations}
	for _, rule := range e.rules {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		value, _, err := rule.program.ContextEval(ctx, input)
		switch {
		case err != nil:
			return nil, false, &RuntimeError{RuleID: rule.hint.RuleID, Detail: err.Error()}
		case value == types.True:
			hints = append(hints, rule.hint)
		case value != types.False:
			return nil, false, &RuntimeError{RuleID: rule.hint.RuleID, Detail: fmt.Sprint(value)}
		}
	}
	return hints, unsupported && len(hints) == 0, nil
}

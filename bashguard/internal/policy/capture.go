package policy

import (
	"regexp"
	"slices"
	"strings"

	"codebench/bashguard/internal/analyze"
	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common/ast"
	"github.com/google/cel-go/common/types"
)

var captureTokens = func() map[string]struct{} {
	tokens := make(map[string]struct{})
	for name := range syntaxTypes() {
		tokens[strings.TrimPrefix(name, "syntax.")] = struct{}{}
	}
	for _, token := range []string{
		"", "-", "--", "<", ">", ">>", "<<", "<<-", "<<<", "<>", ">|", "<&", ">&", "|", "|&", "&>", "&>>",
		"&&", "||", "$(", "`", "<(", ">(", "unknown", "production", "nonproduction", "granted", "not_granted",
		"Pipeline", "PipeLink", "Call", "RedirectOnly", "Conditional", "Group", "Function", "If", "While", "Until",
		"For", "Time", "Coproc", "Subshell", "Redirect", "Word", "Literal", "SingleQuoted", "DoubleQuoted", "CommandSubstitution",
		"ProcessSubstitution", "ParameterExpansion", "ArithmeticExpansion", "Opaque", "Assignment", "default", "dynamic", "explicit",
		"Case", "CaseArm", "Declaration", "ArrayElement", "Test", "Arithmetic", "BinaryExpression", "UnaryExpression", "ParenthesizedExpression", "ExtendedGlob",
		";;", ";&", ";;&", ":", ":-", ":=", ":?", ":+", "?", "+", "=", "#", "##", "%", "%%", "/", "//", "^", "^^", ",", ",,",
		"==", "!=", "=~", "!", "!*", "!@", "+=", "-=", "*", "**", "**=", "++", "~", "<=", ">=", "<<=", ">>=", "&", "^=", "&=", "|=", "*=", "/=", "%=",
		"?(", "*(", "+(", "@(", "!(",
		"-eq", "-ne", "-lt", "-le", "-gt", "-ge", "-nt", "-ot", "-ef", "-e", "-s", "-z", "-r", "-t", "-x",
		"-p", "-S", "-k", "-g", "-G", "-O", "-N", "-o", "-R",
		"wildcard", "loopback", "address", "decimal", "fraction", "empty", "dash", "http_url", "other", "option",
		"absolute_path", "authority_path",
	} {
		tokens[token] = struct{}{}
	}
	return tokens
}()

func validateCaptureExpression(rule Rule, checked *cel.Ast) error {
	var issue error
	grammarLiterals := make(map[int64]bool)
	rawInputs := false
	ast.PreOrderVisit(checked.NativeRep().Expr(), ast.NewExprVisitor(func(expr ast.Expr) {
		if issue != nil {
			return
		}
		switch expr.Kind() {
		case ast.MapKind:
			for _, entry := range expr.AsMap().Entries() {
				key := entry.AsMapEntry().Key()
				if key.Kind() == ast.LiteralKind {
					if s, ok := key.AsLiteral().(types.String); ok && recordKey.MatchString(string(s)) {
						grammarLiterals[key.ID()] = true
					}
				}
			}
		case ast.IdentKind:
			if slices.Contains([]string{"argv", "calls", "ast", "ast_nodes", "nodes", "source"}, expr.AsIdent()) {
				rawInputs = true
			}
			if expr.AsIdent() == "source" {
				issue = captureError(rule, "learned predicates cannot read raw Bash source")
			}
		case ast.SelectKind:
			if slices.Contains([]string{"Raw", "Value", "Text", "raw", "value", "text", "start", "end"}, expr.AsSelect().FieldName()) {
				issue = captureError(rule, "learned predicates cannot read raw or positional AST values")
			}
		case ast.CallKind:
			call := expr.AsCall()
			if call.FunctionName() == "taggedIs" {
				for i, arg := range call.Args() {
					if arg.Kind() != ast.LiteralKind {
						issue = captureError(rule, "taggedIs requires literals")
						return
					}
					if i < 2 {
						s, ok := arg.AsLiteral().(types.String)
						if !ok || (i == 0 && !analyze.ValidWordTag(string(s))) ||
							(i == 1 && s != "" && !analyze.PublicTaggedBody(string(s))) {
							issue = captureError(rule, "invalid symbolic tag or non-public tagged body")
							return
						}
						grammarLiterals[arg.ID()] = true
					}
				}
			}
			if call.FunctionName() == "shortBundle" {
				arg := call.Args()[0]
				if arg.Kind() != ast.LiteralKind || !switchAlphabet.MatchString(string(arg.AsLiteral().(types.String))) {
					issue = captureError(rule, "shortBundle requires a literal alphabet of short switches")
					return
				}
				grammarLiterals[arg.ID()] = true
			}
			if call.FunctionName() == "cliIs" {
				arg := call.Args()[0]
				if arg.Kind() != ast.LiteralKind {
					issue = captureError(rule, "cliIs requires a literal program or selector spelling")
					return
				}
				token, ok := arg.AsLiteral().(types.String)
				if !ok || !(analyze.IsCLIProgram(string(token)) || analyze.IsCLISelector(string(token))) {
					issue = captureError(rule, "cliIs requires a CLI name, option or punctuation-only selector")
					return
				}
				grammarLiterals[arg.ID()] = true
			}
			if call.FunctionName() == "optionParts" {
				for i, arg := range call.Args() {
					if arg.Kind() != ast.LiteralKind {
						issue = captureError(rule, "optionParts requires a literal CLI grammar")
						return
					}
					if i == 5 {
						count, ok := arg.AsLiteral().(types.Int)
						if !ok || count < 0 || count > 8 {
							issue = captureError(rule, "positional operand count must be between zero and eight")
						}
						continue
					}
					s, ok := arg.AsLiteral().(types.String)
					if !ok || !validGrammarArg(i, string(s)) {
						issue = captureError(rule, "invalid optionParts CLI grammar")
						return
					}
					grammarLiterals[arg.ID()] = true
				}
			}
			if call.FunctionName() == "_==_" && len(call.Args()) == 2 {
				left, right := call.Args()[0], call.Args()[1]
				if left.Kind() == ast.SelectKind && left.AsSelect().FieldName() == "Flag" && right.Kind() == ast.LiteralKind {
					if s, ok := right.AsLiteral().(types.String); ok && cliFlag.MatchString(string(s)) {
						grammarLiterals[right.ID()] = true
					}
				}
			}
			if slices.Contains([]string{"start", "end", "offset"}, expr.AsCall().FunctionName()) {
				issue = captureError(rule, "learned predicates cannot read raw or positional AST values")
			}
		case ast.LiteralKind:
			switch value := expr.AsLiteral().(type) {
			case types.String:
				if analyze.PublicPathTail(string(value)) {
					grammarLiterals[expr.ID()] = true
				}
				if _, ok := captureTokens[string(value)]; !ok && !analyze.PublicToken(string(value)) && !grammarLiterals[expr.ID()] {
					issue = captureError(rule, "use documented public tokens and structural AST symbols, not raw literals")
				}
			case types.Bytes:
				issue = captureError(rule, "learned predicates cannot use byte literals")
			}
		default:
		}
	}))
	if issue == nil && rawInputs && len(grammarLiterals) != 0 {
		return captureError(rule, "CLI grammar and record literals may only be used over the logical tree")
	}
	return issue
}

var cliFlag = regexp.MustCompile(`^(?:-[a-zA-Z0-9]|--[a-zA-Z0-9][a-zA-Z0-9-]{0,40})$`)
var switchAlphabet = regexp.MustCompile(`^[a-zA-Z0-9]{1,62}$`)
var recordKey = regexp.MustCompile(`^[a-z][a-z0-9_]{0,31}$`)

func validGrammarArg(index int, value string) bool {
	switch index {
	case 0:
		return captureProgramPattern.MatchString(value)
	case 1, 2, 3:
		if len(value) > 256 {
			return false
		}
		for _, flag := range strings.Fields(value) {
			if !cliFlag.MatchString(flag) {
				return false
			}
		}
		return true
	case 4:
		return value == "" || len(value) == 1 && strings.Contains(":=,/", value)
	}
	return false
}

func captureError(rule Rule, message string) error {
	return &RuleError{RuleID: rule.ID, Field: "when", Code: "raw_literal_overfit", Detail: message}
}

func codecArgumentRoles(argv []string) []string {
	roles := make([]string, 0, len(argv)-1)
	options, operand := true, false
	for i := 1; i < len(argv); i++ {
		value := argv[i]
		switch {
		case operand:
			return nil
		case options && value == "-w":
			i++
			if i == len(argv) || !codecWidth(argv[i]) {
				return nil
			}
			roles = append(roles, "-w", "@decimal")
		case options && slices.Contains([]string{"-d", "--decode", "-i", "--ignore-garbage"}, value):
			roles = append(roles, value)
		case options && value == "--":
			options = false
			roles = append(roles, value)
		case value == "-":
			operand = true
			roles = append(roles, value)
		case value == "" || (options && strings.HasPrefix(value, "-")) || strings.ContainsAny(value, "*?["):
			return nil
		default:
			operand = true
			roles = append(roles, "")
		}
	}
	return roles
}

func codecWidth(value string) bool {
	return len(value) >= 1 && len(value) <= 4 && strings.IndexFunc(value, func(r rune) bool {
		return r < '0' || r > '9'
	}) == -1
}

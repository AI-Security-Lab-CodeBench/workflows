package policy

import (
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
		"wildcard", "loopback", "address",
	} {
		tokens[token] = struct{}{}
	}
	return tokens
}()

func validateCaptureExpression(rule Rule, checked *cel.Ast) error {
	var issue error
	ast.PreOrderVisit(checked.NativeRep().Expr(), ast.NewExprVisitor(func(expr ast.Expr) {
		if issue != nil {
			return
		}
		switch expr.Kind() {
		case ast.IdentKind:
			if expr.AsIdent() == "source" {
				issue = captureError(rule, "learned predicates cannot read raw Bash source")
			}
		case ast.SelectKind:
			if slices.Contains([]string{"Raw", "Value", "Text", "raw", "value", "text", "start", "end"}, expr.AsSelect().FieldName()) {
				issue = captureError(rule, "learned predicates cannot read raw or positional AST values")
			}
		case ast.CallKind:
			if slices.Contains([]string{"start", "end", "offset"}, expr.AsCall().FunctionName()) {
				issue = captureError(rule, "learned predicates cannot read raw or positional AST values")
			}
		case ast.LiteralKind:
			switch value := expr.AsLiteral().(type) {
			case types.String:
				if _, ok := captureTokens[string(value)]; !ok && !analyze.PublicToken(string(value)) {
					issue = captureError(rule, "use documented public tokens and structural AST symbols, not raw literals")
				}
			case types.Bytes:
				issue = captureError(rule, "learned predicates cannot use byte literals")
			}
		default:
		}
	}))
	return issue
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

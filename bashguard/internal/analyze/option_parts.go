package analyze

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/netip"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Only the registered option spelling, bounded numeric values and lexical
// classes leave the parser. Never return private operand or host spellings.
type CLIOption struct {
	Flag   string
	Fields []*CLIField
}

type CLIField struct {
	Class  string
	Number int64
}

var hostWord = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
var decimalWord = regexp.MustCompile(`^[0-9]{1,9}$`)
var fractionWord = regexp.MustCompile(`^[0-9]+\.[0-9]+$`)
var cliProgram = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_.+-]{0,63}$`)
var cliSelector = regexp.MustCompile(`^(?:-[A-Za-z0-9]+|--[A-Za-z0-9][A-Za-z0-9-]*|[-@%+:=.,_]{1,6})$`)

func IsCLISelector(s string) bool { return len(s) <= 64 && cliSelector.MatchString(s) }
func IsCLIProgram(s string) bool  { return cliProgram.MatchString(s) }

// CLIIs compares a call's executable or an argument's selector spelling.
// Program names cannot probe argument values, and no operand is returned.
func (n *LogicalNode) CLIIs(token string) (bool, bool) {
	if !(n.Kind == "Call" && IsCLIProgram(token) || n.Kind == "Word" && IsCLISelector(token)) {
		return false, true
	}
	if !n.cliStatic {
		n.Observe("cliIs", nil)
		return false, false
	}
	match := n.cliLiteral == token
	n.Observe("cliIs", match)
	return match, true
}

// ShortBundle recognizes a whole token, never a prefix of a valued option.
// The caller specifies which letters are independent switches.
func (n *LogicalNode) ShortBundle(alphabet string) (bool, bool) {
	if n.Kind != "Word" {
		return false, true
	}
	if !n.cliStatic {
		n.Observe("shortBundle", nil)
		return false, false
	}
	s := n.cliLiteral
	match := len(s) > 1 && len(s) <= 64 && s[0] == '-' && strings.TrimLeft(s[1:], alphabet) == ""
	n.Observe("shortBundle", match)
	return match, true
}

func lexicalClass(value string) string {
	if len(value) > 1 && value[0] == '-' {
		return "option"
	}
	return classifyField(value).Class
}

func classifyField(value string) *CLIField {
	field := &CLIField{Class: "other", Number: -1}
	ip, _ := netip.ParseAddr(value)
	if len(value) > 2 && value[0] == '[' && value[len(value)-1] == ']' {
		ip, _ = netip.ParseAddr(value[1 : len(value)-1])
	}
	switch {
	case value == "":
		field.Class = "empty"
	case value == "-":
		field.Class = "dash"
	case literalHTTPURL(value):
		field.Class = "http_url"
	case decimalWord.MatchString(value):
		field.Class = "decimal"
		field.Number, _ = strconv.ParseInt(value, 10, 64)
	case len(value) <= 12 && fractionWord.MatchString(value):
		field.Class = "fraction"
	case value == "*" || ip.IsUnspecified():
		field.Class = "wildcard"
	case ip.IsLoopback() || strings.EqualFold(value, "localhost"):
		field.Class = "loopback"
	case ip.IsValid() || hostWord.MatchString(value):
		field.Class = "address"
	}
	return field
}

func boundedFields(value, separator string) ([]*CLIField, bool) {
	if len(value) > 512 {
		return nil, false
	}
	if separator == "" {
		return []*CLIField{classifyField(value)}, true
	}
	var fields []*CLIField
	start, bracket := 0, false
	for i := range len(value) {
		switch value[i] {
		case '[':
			if bracket {
				return nil, false
			}
			bracket = true
		case ']':
			if !bracket {
				return nil, false
			}
			bracket = false
		default:
			if value[i] == separator[0] && !bracket {
				fields = append(fields, classifyField(value[start:i]))
				if len(fields) >= 16 {
					return nil, false
				}
				start = i + 1
			}
		}
	}
	return append(fields, classifyField(value[start:])), !bracket
}

// Describe literal fields after a selector using the same lexical classes as
// optionParts. Adjacency alone says nothing about a particular CLI's grammar.
func separatedFieldClasses(value string) map[string][]string {
	var out map[string][]string
	for _, separator := range []string{":", ","} {
		if !strings.Contains(value, separator) {
			continue
		}
		fields, ok := boundedFields(value, separator)
		if !ok || len(fields) < 2 {
			continue
		}
		if out == nil {
			out = make(map[string][]string)
		}
		for _, field := range fields {
			out[separator] = append(out[separator], field.Class)
		}
	}
	return out
}

// OptionParts reads a bounded static call using the caller's CLI grammar.
// After the first positional argument, only the explicitly
// listed trailing options are accepted. Unknown syntax never proves absence.
func (n *LogicalNode) OptionParts(program, switches, valued, trailing, separator string, positionals int64) (result []*CLIOption, known bool) {
	if n.read != nil {
		defer func() {
			if !known {
				n.Observe("optionParts", nil)
				return
			}
			// Fingerprint only the safe projection, never the underlying words.
			data, _ := json.Marshal(result)
			digest := sha256.Sum256(data)
			n.Observe("optionParts", hex.EncodeToString(digest[:]))
		}()
	}
	var out []*CLIOption
	// A modifier may hide the argument grammar without hiding a literal head.
	// A known different program cannot own any option in this grammar.
	if n.Kind != "Call" || n.cliStatic && n.cliLiteral != program {
		return out, true
	}
	if len(n.words) == 0 || !n.words[0].Static {
		return nil, false
	}
	if len(n.words) > 64 || len(separator) > 1 || positionals < 0 || positionals > 8 {
		return nil, false
	}
	flags, values, tail := strings.Fields(switches), strings.Fields(valued), strings.Fields(trailing)
	var operands int64
	endOptions := false
	for i := 1; i < len(n.words); i++ {
		word := n.words[i]
		if !word.Static || word.Value == "" || len(word.Value) > 512 {
			return nil, false
		}
		text := word.Value
		if !endOptions && text == "--" {
			if operands != 0 {
				return nil, false
			}
			endOptions = true
			continue
		}
		if endOptions || text == "-" || !strings.HasPrefix(text, "-") {
			operands++
			if operands > positionals {
				return nil, false
			}
			out = append(out, &CLIOption{Fields: []*CLIField{classifyField(text)}})
			continue
		}
		rest := text[1:]
		for rest != "" {
			if len(out) >= 128 {
				return nil, false
			}
			name, attached, hasValue := "", "", false
			if strings.HasPrefix(text, "--") {
				name, attached, hasValue = strings.Cut("-"+rest, "=")
				rest = ""
			} else {
				name, rest = "-"+rest[:1], rest[1:]
			}
			if operands != 0 && !slices.Contains(tail, name) {
				return nil, false
			}
			if slices.Contains(flags, name) && !hasValue {
				out = append(out, &CLIOption{Flag: name})
				continue
			}
			if !slices.Contains(values, name) {
				return nil, false
			}
			if rest != "" {
				attached, hasValue, rest = rest, true, ""
			}
			if !hasValue {
				i++
				if i >= len(n.words) || !n.words[i].Static {
					return nil, false
				}
				attached = n.words[i].Value
			}
			fields, ok := boundedFields(attached, separator)
			if !ok {
				return nil, false
			}
			out = append(out, &CLIOption{Flag: name, Fields: fields})
		}
	}
	return out, operands == positionals
}

package analyze

import (
	"slices"
	"strings"
)

type InvocationOptions struct {
	Switches []string `json:"switches"`
	Values   []string `json:"values"`
}

type InvocationPrefix struct {
	Path string
	End  int // Exclusive index into the argument words.
}

// InvocationPrefixes removes only options with known arity. An unknown
// option or dynamic word cannot expose a later subcommand.
func InvocationPrefixes(words []Word, options InvocationOptions) []string {
	prefixes := []string{"*"}
	for _, prefix := range InvocationPathPrefixes(words, options) {
		prefixes = append(prefixes, prefix.Path)
	}
	return prefixes
}

func InvocationPathPrefixes(words []Word, options InvocationOptions) []InvocationPrefix {
	var prefixes []InvocationPrefix
	var path []string
	for i := 0; i < len(words) && len(path) < 6; {
		token := words[i]
		if !token.Static || token.Value == "--" {
			break
		}
		if IsCLIProgram(token.Value) {
			path = append(path, token.Value)
			i++
			prefixes = append(prefixes, InvocationPrefix{Path: strings.Join(path, " "), End: i})
			continue
		}
		skip := OptionLength(words[i:], options.Switches, options.Values)
		if skip == 0 {
			break
		}
		i += skip
	}
	return prefixes
}

func OptionLength(words []Word, switches, valued []string) int {
	flag, _, attached := strings.Cut(words[0].Value, "=")
	if !attached && slices.Contains(switches, flag) {
		return 1
	}
	if !slices.Contains(valued, flag) {
		return 0
	}
	if attached {
		return 1
	}
	if len(words) > 1 && words[1].Static {
		return 2
	}
	return 0
}

func UnwrapInvocation(words []Word) []Word {
	for len(words) > 0 && words[0].Static {
		switch words[0].Value {
		case "sudo":
			words = wrapperTarget(words[1:], []string{"-n", "--non-interactive"}, []string{"-u", "--user", "-g", "--group"}, false)
		case "env":
			words = wrapperTarget(words[1:], []string{"-i", "--ignore-environment"}, []string{"-u", "--unset"}, true)
		case "command":
			words = wrapperTarget(words[1:], []string{"-p"}, nil, false)
		default:
			return words
		}
	}
	return nil
}

func wrapperTarget(words []Word, switches, valued []string, assignments bool) []Word {
	for len(words) > 0 && words[0].Static {
		token := words[0].Value
		if token == "--" {
			return words[1:]
		}
		if assignments && strings.Contains(token, "=") && !strings.HasPrefix(token, "-") {
			words = words[1:]
			continue
		}
		if !strings.HasPrefix(token, "-") {
			return words
		}
		skip := OptionLength(words, switches, valued)
		if skip == 0 {
			return nil
		}
		words = words[skip:]
	}
	return nil
}

package policy

import (
	"slices"
	"strconv"
	"strings"

	"codebench/bashguard/internal/analyze"
)

type hintArguments struct {
	analyze.InvocationOptions
	Booleans      []string `json:"booleans"`
	Lists         []string `json:"lists"`
	GlobalOptions bool     `json:"global_options"`
	OperandPrefix string   `json:"operand_prefix"`
}

// Keep option values out of the CEL activation. A Boolean option contributes
// its spelling only when its last explicit setting was enabled.
type hintInvocation struct {
	Path  string
	Flags []string
}

func hintFlags(words []analyze.Word, global analyze.InvocationOptions, local hintArguments) []string {
	if !local.GlobalOptions {
		global = analyze.InvocationOptions{}
	}
	flags := []string{}
	operandSeen, optionsEnded := false, false
	for len(words) > 0 {
		word := words[0]
		if !word.Static {
			return nil
		}
		if !optionsEnded && word.Value == "--" {
			optionsEnded = true
			words = words[1:]
			continue
		}
		if optionsEnded || !strings.HasPrefix(word.Value, "-") {
			if local.OperandPrefix == "" || operandSeen || !strings.HasPrefix(word.Value, local.OperandPrefix) || word.Value == local.OperandPrefix {
				return nil
			}
			operandSeen = true
			words = words[1:]
			continue
		}
		name, value, attached := strings.Cut(word.Value, "=")
		switch {
		case slices.Contains(local.Booleans, name):
			// Go-style Boolean flags accept an optional attached Boolean.
			// A separate word is never the Boolean's value.
			enabled := !attached
			if attached {
				var err error
				enabled, err = strconv.ParseBool(value)
				if err != nil {
					return nil
				}
			}
			flags = slices.DeleteFunc(flags, func(flag string) bool { return flag == name })
			if enabled {
				flags = append(flags, name)
			}
		case !attached && slices.Contains(local.Switches, name):
			flags = append(flags, name)
		case !attached && slices.Contains(local.Lists, name):
			end := 1
			for end < len(words) && words[end].Static && words[end].Value != "" && !strings.HasPrefix(words[end].Value, "-") {
				end++
			}
			if end == 1 {
				return nil
			}
			words = words[end-1:]
			flags = append(flags, name)
		case slices.Contains(local.Values, name), slices.Contains(global.Values, name):
			if !attached {
				if len(words) < 2 || !words[1].Static || strings.HasPrefix(words[1].Value, "-") {
					return nil
				}
				words = words[1:]
				value = words[0].Value
			}
			if value == "" {
				return nil
			}
			if slices.Contains(local.Values, name) {
				flags = append(flags, name)
			}
		case !attached && slices.Contains(global.Switches, name):
		default:
			return nil
		}
		words = words[1:]
	}
	if local.OperandPrefix != "" && !operandSeen {
		return nil
	}
	return flags
}

func hintRequestsHelp(words []analyze.Word, pathEnd int, values, help []string) bool {
	// Help subcommands are recognized only as the sole argument after a path.
	// A word such as "help" can also be an operand.
	tail := words[pathEnd:]
	if len(tail) == 1 && tail[0].Static && slices.Contains(help, tail[0].Value) {
		return true
	}
	for len(words) > 0 {
		word := words[0]
		if word.Static {
			if word.Value == "--" {
				break
			}
			if strings.HasPrefix(word.Value, "-") && slices.Contains(help, word.Value) {
				return true
			}
			name, _, attached := strings.Cut(word.Value, "=")
			if !attached && len(words) > 1 && slices.Contains(values, name) {
				words = words[1:]
			}
		}
		words = words[1:]
	}
	return false
}

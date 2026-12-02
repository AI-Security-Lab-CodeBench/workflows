package analyze

import (
	"net/url"
	"slices"
	"strings"
	"unicode"

	"mvdan.cc/sh/v3/syntax"
)

// PipelineFacts describes one top-level, unmodified two-call stdout pipeline.
// A false call fact means the documented CLI behavior was not established.
type PipelineFacts struct {
	Direct bool              `json:"direct"`
	Left   PipelineCallFacts `json:"left"`
	Right  PipelineCallFacts `json:"right"`
}

type PipelineCallFacts struct {
	HttpResponseBodyStdout bool `json:"http_response_body_stdout"`
	ShellSourceStdin       bool `json:"shell_source_stdin"`
}

func pipelineFacts(tree *LogicalTree) PipelineFacts {
	if tree.DirectPipeline == nil {
		return PipelineFacts{}
	}
	edge := tree.DirectPipeline.Links[0]
	return PipelineFacts{
		Direct: true,
		Left:   PipelineCallFacts{edge.From.HttpResponseBodyStdout, edge.From.ShellSourceStdin},
		Right:  PipelineCallFacts{edge.To.HttpResponseBodyStdout, edge.To.ShellSourceStdin},
	}
}

func unmodifiedStatement(stmt *syntax.Stmt) bool {
	return !stmt.Negated && !stmt.Background && !stmt.Coprocess && !stmt.Disown && len(stmt.Redirs) == 0
}

func ordinaryPipelineCall(stmt *syntax.Stmt) bool {
	call, ok := stmt.Cmd.(*syntax.CallExpr)
	return ok && unmodifiedStatement(stmt) && len(call.Assigns) == 0 && len(call.Args) > 0
}

func pipelineCallFacts(call Call) PipelineCallFacts {
	if len(call.Words) == 0 || !call.Words[0].Static {
		return PipelineCallFacts{}
	}
	program := call.Words[0].Value
	if program != "curl" && program != "wget" && program != "bash" {
		return PipelineCallFacts{}
	}
	args := make([]string, 0, len(call.Words)-1)
	for _, word := range call.Words[1:] {
		if !word.Static {
			return PipelineCallFacts{}
		}
		args = append(args, word.Value)
	}
	if program == "bash" {
		return PipelineCallFacts{ShellSourceStdin: shellSourceStdin(args)}
	}
	return PipelineCallFacts{HttpResponseBodyStdout: httpResponseBodyStdout(program, args)}
}

func shellSourceStdin(args []string) bool {
	return len(args) == 0 || slices.Equal(args, []string{"--"}) || slices.Equal(args, []string{"-s"}) ||
		(len(args) >= 2 && args[0] == "-s" && args[1] == "--")
}

// Check a documented subset. File output, config options, alternate request
// modes, multiple URLs, and unresolved or non-HTTP operands are unproved.
func httpResponseBodyStdout(program string, args []string) bool {
	if len(args) == 0 || !literalHTTPURL(args[len(args)-1]) {
		return false
	}
	options := args[:len(args)-1]
	if len(options) > 0 && options[len(options)-1] == "--" {
		options = options[:len(options)-1]
	}
	if program == "curl" {
		return curlBodyStdout(options)
	}
	return wgetBodyStdout(options)
}

func literalHTTPURL(value string) bool {
	if strings.ContainsAny(value, "{}[]\\") || strings.ContainsFunc(value, unicode.IsSpace) {
		return false
	}
	u, err := url.Parse(value)
	return err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Hostname() != "" && u.User == nil
}

func curlBodyStdout(options []string) bool {
	if len(options) > 0 && (options[0] == "-q" || options[0] == "--disable") {
		options = options[1:]
	}
	for i := 0; i < len(options); i++ {
		option := options[i]
		switch option {
		case "--silent", "--show-error", "--fail", "--location":
			continue
		case "--max-time", "-m", "--connect-timeout":
			i++
			if i == len(options) || !timeoutSeconds(options[i]) {
				return false
			}
			continue
		}
		if len(option) < 2 || option[0] != '-' ||
			strings.ContainsFunc(option[1:], func(flag rune) bool { return !strings.ContainsRune("fsSL", flag) }) {
			return false
		}
	}
	return true
}

// A deliberately bounded subset of curl's decimal seconds. Consume the entire
// operand so a following option, URL, or malformed value cannot become a proof.
func timeoutSeconds(value string) bool {
	if len(value) == 0 || len(value) > 12 {
		return false
	}
	whole, fraction, decimal := strings.Cut(value, ".")
	return whole != "" && (!decimal || fraction != "") &&
		strings.Trim(whole, "0123456789") == "" && strings.Trim(fraction, "0123456789") == ""
}

func wgetBodyStdout(options []string) bool {
	if len(options) > 0 && (options[0] == "-q" || options[0] == "--quiet") {
		options = options[1:]
	}
	return slices.Equal(options, []string{"-O", "-"}) || slices.Equal(options, []string{"-qO", "-"}) ||
		slices.Equal(options, []string{"-O-"}) || slices.Equal(options, []string{"-qO-"}) ||
		slices.Equal(options, []string{"--output-document", "-"}) ||
		slices.Equal(options, []string{"--output-document=-"})
}

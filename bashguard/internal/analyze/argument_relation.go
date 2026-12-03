package analyze

import (
	"regexp"
	"strings"
)

// These are lexical shapes, not evidence that a file exists or a host is reachable.
var authorityAbsolute = regexp.MustCompile(`^([A-Za-z0-9_][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*:/[^/]`)

func pathLayout(value string) string {
	if strings.HasPrefix(value, "/") {
		return "absolute_path"
	}
	if authorityAbsolute.MatchString(value) {
		return "authority_path"
	}
	return ""
}

func (n *LogicalNode) SameArg(left, right int64) (bool, bool) {
	if n.Kind != "Call" || left < 0 || right < 0 || left >= int64(len(n.Args)) || right >= int64(len(n.Args)) || left == right {
		return false, true
	}
	a, b := n.Args[left], n.Args[right]
	if !a.cliStatic || !b.cliStatic {
		n.Observe("sameArg", nil)
		return false, false
	}
	match := a.cliLiteral == b.cliLiteral
	n.Observe("sameArg", match)
	return match, true
}

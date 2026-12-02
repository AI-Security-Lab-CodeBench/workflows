package analyze

import (
	"regexp"
	"strings"
)

var symbolicTag = regexp.MustCompile(`^[A-Z][A-Z0-9-]{1,23}$`)

func ValidWordTag(s string) bool { return symbolicTag.MatchString(s) }

// Only already-public command words, optionally with one public switch, may
// be compared inside a tagged value. A hostname, path or free text stays opaque.
func PublicTaggedBody(s string) bool {
	name, flag, hasFlag := strings.Cut(s, " ")
	name = strings.TrimPrefix(name, "/usr/bin/")
	if strings.HasPrefix(s, "/bin/") {
		name = strings.TrimPrefix(name, "/bin/")
	}
	return IsCLIProgram(name) && PublicToken(name) &&
		(!hasFlag || strings.HasPrefix(flag, "-") && PublicToken(flag))
}

type TaggedWord struct {
	Tag        string `json:"tag"`
	PublicBody string `json:"public_body,omitempty"`
	Modified   bool   `json:"modified,omitempty"`
}

func taggedWord(value string) *TaggedWord {
	tag, rest, ok := strings.Cut(value, ":")
	if !ok || !ValidWordTag(tag) || rest == "" {
		return nil
	}
	body, _, modified := strings.Cut(rest, ",")
	result := &TaggedWord{Tag: tag, Modified: modified}
	if PublicTaggedBody(body) {
		result.PublicBody = body
	}
	return result
}

func (n *LogicalNode) TaggedIs(tag, body string, allowModifiers bool) (bool, bool) {
	if n.Kind != "Word" {
		return false, true
	}
	if !n.cliStatic {
		n.Observe("taggedIs", nil)
		return false, false
	}
	v := n.tagged
	match := v != nil && v.Tag == tag && (body == "" || v.PublicBody == body) && (allowModifiers || !v.Modified)
	n.Observe("taggedIs", match)
	return match, true
}

package analyze

import (
	"net/netip"
	"regexp"
	"strconv"
	"strings"
)

// Only static TCP specifications. Bind and target hosts are never exported.
var tcpForward = regexp.MustCompile(`^(?:(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.*_-]*):)?([0-9]{1,5}):(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9._-]+):([0-9]{1,5})$`)

type forwardOperand struct {
	option, scope  string
	listen, target int64
	word           int
}

func parseForward(option, spec string) (forwardOperand, bool) {
	fields := tcpForward.FindStringSubmatch(spec)
	if fields == nil {
		return forwardOperand{}, false
	}
	listen, _ := strconv.ParseInt(fields[2], 10, 64)
	target, _ := strconv.ParseInt(fields[4], 10, 64)
	if listen > 65535 || target < 1 || target > 65535 || (listen == 0 && option == "-L") {
		return forwardOperand{}, false
	}
	for _, host := range []string{fields[1], fields[3]} {
		if strings.HasPrefix(host, "[") {
			ip, err := netip.ParseAddr(strings.Trim(host, "[]"))
			if err != nil || !ip.Is6() {
				return forwardOperand{}, false
			}
		}
	}
	bind := fields[1]
	ip, _ := netip.ParseAddr(strings.Trim(bind, "[]"))
	scope := "address"
	switch {
	case bind == "" && !strings.HasPrefix(spec, ":"):
		scope = "default"
	case bind == "" || bind == "*" || ip.IsUnspecified():
		scope = "wildcard"
	case strings.EqualFold(bind, "localhost") || ip.IsLoopback():
		scope = "loopback"
	case strings.Contains(bind, "*"):
		return forwardOperand{}, false
	}
	return forwardOperand{option: option, scope: scope, listen: listen, target: target}, true
}

// Parse option ownership before publishing any observations. An unknown option
// may take the next word; scanning ahead for "-L" would misassign that word.
func markForwardOperands(words []Word, args []*LogicalNode) {
	var forwards []forwardOperand
	destination := false
	for i := 0; i < len(words); i++ {
		word := words[i]
		if !word.Static || word.Value == "" {
			return
		}
		if destination {
			// Support the common trailing no-command option but never scan a
			// remote command's argv for local SSH options.
			if word.Value != "-N" {
				return
			}
			continue
		}
		if !strings.HasPrefix(word.Value, "-") {
			destination = true
			continue
		}
		options := word.Value[1:]
		if options == "" {
			return
		}
		for len(options) > 0 {
			option := options[0]
			options = options[1:]
			switch option {
			case '4', '6', 'C', 'M', 'N', 'n', 'q', 'T', 'v':
				continue
			case 'i', 'o', 'p', 'S', 'l', 'L', 'R':
				value := options
				if value == "" {
					i++
					if i == len(words) || !words[i].Static || words[i].Value == "" {
						return
					}
					value = words[i].Value
				}
				if option == 'L' || option == 'R' {
					forward, ok := parseForward("-"+string(option), value)
					if !ok {
						return
					}
					forward.word = i
					forwards = append(forwards, forward)
				}
				options = ""
			default:
				return
			}
		}
	}
	if destination {
		for _, f := range forwards {
			node := args[f.word]
			node.ForwardOption, node.BindScope = f.option, f.scope
			node.ListenPort, node.TargetPort = f.listen, f.target
		}
	}
}

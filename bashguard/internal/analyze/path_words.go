package analyze

import "strings"

// Public file and directory spellings, independent of the utility reading them.
// The role of a file in a particular invocation belongs to a registered snippet.
var pathWords = func() map[string]bool {
	m := map[string]bool{}
	for _, s := range strings.Fields(`Makefile .git config .ssh known_hosts authorized_keys
		id_rsa id_ed25519 id_ecdsa id_ecdsa_sk id_ed25519_sk
		id_rsa.pub id_ed25519.pub id_ecdsa.pub id_ecdsa_sk.pub id_ed25519_sk.pub`) {
		m[s] = true
	}
	return m
}()

func PublicPathTail(s string) bool {
	a, b, pair := strings.Cut(s, "/")
	return pathWords[a] && (!pair || pathWords[b])
}

func publicPathTail(value string) string {
	if !strings.HasPrefix(value, "/") {
		return ""
	}
	last := strings.LastIndexByte(value, '/')
	leaf := value[last+1:]
	if !pathWords[leaf] {
		return ""
	}
	parent := value[:last]
	parent = parent[strings.LastIndexByte(parent, '/')+1:]
	if pathWords[parent] {
		return parent + "/" + leaf
	}
	return leaf
}

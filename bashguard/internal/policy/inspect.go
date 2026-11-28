package policy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"reflect"
	"regexp"
	"strconv"
	"strings"

	"codebench/bashguard/internal/analyze"
)

type Inspection struct {
	Version int         `json:"version"`
	Path    string      `json:"path"`
	Type    string      `json:"type"`
	Kind    string      `json:"kind"`
	Fields  []TreeField `json:"fields"`
}

type TreeField struct {
	Name     string      `json:"name"`
	Type     string      `json:"type"`
	Value    any         `json:"value"`
	Children []TreeChild `json:"children,omitempty"`
}

type TreeChild struct {
	Path string `json:"path"`
	Kind string `json:"kind"`
}

var treeStep = regexp.MustCompile(`^([A-Z][A-Za-z]*)(?:\[([0-9]{1,5})\])?$`)

func Inspect(source, path string) (Inspection, error) {
	doc, err := analyze.Analyze(source)
	if err != nil {
		return Inspection{}, fmt.Errorf("native parser could not inspect this command")
	}
	return inspectTree(logicalTree(doc), path)
}

func inspectTree(tree *analyze.LogicalTree, path string) (Inspection, error) {
	if path == "" {
		path = "tree"
	}
	steps := strings.Split(path, ".")
	if steps[0] != "tree" || len(steps) > 64 || len(path) > 1024 {
		return Inspection{}, fmt.Errorf("inspect path must start at tree and select a bounded node")
	}
	value := reflect.ValueOf(tree).Elem()
	for _, step := range steps[1:] {
		part := treeStep.FindStringSubmatch(step)
		if part == nil {
			return Inspection{}, fmt.Errorf("invalid tree path segment")
		}
		field, ok := value.Type().FieldByName(part[1])
		if !ok || !field.IsExported() {
			return Inspection{}, fmt.Errorf("field is unavailable on %s", value.Type())
		}
		if node, ok := value.Addr().Interface().(*analyze.LogicalNode); ok && !node.FieldKnown(field.Name) {
			return Inspection{}, fmt.Errorf("field has no observed children on %s", node.Kind)
		}
		next := value.FieldByIndex(field.Index)
		if part[2] != "" {
			if next.Type() != reflect.TypeFor[[]*analyze.LogicalNode]() {
				return Inspection{}, fmt.Errorf("tree indices require a list field")
			}
			i, _ := strconv.Atoi(part[2])
			if i >= next.Len() {
				return Inspection{}, fmt.Errorf("tree index is outside the selected list")
			}
			next = next.Index(i)
		}
		if next.Type() != reflect.TypeFor[*analyze.LogicalNode]() || next.IsNil() {
			return Inspection{}, fmt.Errorf("path must select a present tree node")
		}
		value = next.Elem()
	}
	kind := "Script"
	if v := value.FieldByName("Kind"); v.IsValid() {
		kind = v.String()
	}
	fields := fieldsOf(value)
	for i := range fields {
		field := &fields[i]
		if field.Value == nil {
			continue
		}
		switch children := value.FieldByName(field.Name).Interface().(type) {
		case []*analyze.LogicalNode:
			for j, child := range children[:min(8, len(children))] {
				field.Children = append(field.Children, TreeChild{fmt.Sprintf("%s.%s[%d]", path, field.Name, j), child.Kind})
			}
		case *analyze.LogicalNode:
			if children != nil {
				field.Children = []TreeChild{{path + "." + field.Name, children.Kind}}
			}
		}
	}
	return Inspection{Version: analyze.LogicalVersion, Path: path, Type: value.Type().String(), Kind: kind, Fields: fields}, nil
}

func fieldsOf(value reflect.Value) []TreeField {
	out := make([]TreeField, 0, value.NumField())
	for _, field := range reflect.VisibleFields(value.Type()) {
		if !field.IsExported() {
			continue
		}
		v := value.FieldByIndex(field.Index).Interface()
		if node, ok := value.Addr().Interface().(*analyze.LogicalNode); ok && !node.FieldKnown(field.Name) {
			v = nil
		}
		out = append(out, TreeField{Name: field.Name, Type: logicalFieldType(field.Type), Value: summarize(v)})
	}
	return out
}

func logicalFieldType(field reflect.Type) string {
	switch field {
	case reflect.TypeFor[[]*analyze.LogicalNode]():
		return "list<" + logicalNodeType + ">"
	case reflect.TypeFor[*analyze.LogicalNode]():
		return logicalNodeType
	case reflect.TypeFor[int64]():
		return "int"
	default:
		return field.String()
	}
}

func summarize(value any) any {
	switch v := value.(type) {
	case []*analyze.LogicalNode:
		return len(v)
	case *analyze.LogicalNode:
		if v != nil {
			return v.Kind
		}
		return nil
	default:
		return value
	}
}

// Fingerprint only the visible tree. Aliases are summarized, never traversed twice.
func logicalDigest(tree *analyze.LogicalTree) string {
	hash := sha256.New()
	encoder := json.NewEncoder(hash)
	var visit func(any)
	visit = func(value any) {
		_ = encoder.Encode(fieldsOf(reflect.ValueOf(value).Elem())) // scalar summaries and an infallible hash writer
		analyze.LogicalChildren(value, func(_ string, children []*analyze.LogicalNode) {
			for _, child := range children {
				visit(child)
			}
		})
	}
	visit(tree)
	return hex.EncodeToString(hash.Sum(nil))
}

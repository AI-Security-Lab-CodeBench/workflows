package policy

import (
	"codebench/bashguard/internal/analyze"
	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/ref"
)

const logicalNodeType = "analyze.LogicalNode"
const logicalTreeType = "analyze.LogicalTree"

type logicalProvider struct{ types.Provider }

func logicalAPI(env *cel.Env) (*cel.Env, error) {
	node := cel.ObjectType(logicalNodeType)
	list := cel.ListType(node)
	walk := cel.FunctionBinding(func(args ...ref.Val) ref.Val {
		walker, ok := args[0].Value().(interface {
			Walk(int64, bool) ([]*analyze.LogicalNode, bool)
		})
		depth, validDepth := args[1].(types.Int)
		cross, validCross := args[2].(types.Bool)
		if !ok || !validDepth || !validCross || depth < 1 || depth > 32 {
			return types.NewErr("walk requires a tree or node, depth 1..32, and a scope boundary boolean")
		}
		children, complete := walker.Walk(int64(depth), bool(cross))
		if !complete {
			return types.NewUnknown(0, nil)
		}
		return env.CELTypeAdapter().NativeToValue(children)
	})
	return env.Extend(
		cel.CustomTypeProvider(logicalProvider{env.CELTypeProvider()}),
		cel.Function("sameArg", cel.MemberOverload("logical_same_arg", []*cel.Type{node, cel.IntType, cel.IntType}, cel.BoolType,
			cel.FunctionBinding(func(args ...ref.Val) ref.Val {
				match, known := args[0].Value().(*analyze.LogicalNode).SameArg(int64(args[1].(types.Int)), int64(args[2].(types.Int)))
				if !known {
					return types.NewUnknown(0, nil)
				}
				return types.Bool(match)
			}))),
		cel.Function("taggedIs", cel.MemberOverload("logical_tagged_is",
			[]*cel.Type{node, cel.StringType, cel.StringType, cel.BoolType}, cel.BoolType,
			cel.FunctionBinding(func(args ...ref.Val) ref.Val {
				match, known := args[0].Value().(*analyze.LogicalNode).TaggedIs(
					string(args[1].(types.String)), string(args[2].(types.String)), bool(args[3].(types.Bool)))
				if !known {
					return types.NewUnknown(0, nil)
				}
				return types.Bool(match)
			}))),
		cel.Function("shortBundle", cel.MemberOverload("logical_short_bundle", []*cel.Type{node, cel.StringType}, cel.BoolType,
			cel.BinaryBinding(func(receiver, token ref.Val) ref.Val {
				match, known := receiver.Value().(*analyze.LogicalNode).ShortBundle(string(token.(types.String)))
				if !known {
					return types.NewUnknown(0, nil)
				}
				return types.Bool(match)
			}))),
		cel.Function("cliIs", cel.MemberOverload("logical_cli_is", []*cel.Type{node, cel.StringType}, cel.BoolType,
			cel.BinaryBinding(func(receiver, token ref.Val) ref.Val {
				match, known := receiver.Value().(*analyze.LogicalNode).CLIIs(string(token.(types.String)))
				if !known {
					return types.NewUnknown(0, nil)
				}
				return types.Bool(match)
			}))),
		cel.Function("unresolved", cel.Overload("unresolved_fact", []*cel.Type{}, cel.DynType,
			cel.FunctionBinding(func(...ref.Val) ref.Val { return types.NewUnknown(0, nil) }))),
		cel.Function("optionParts", cel.MemberOverload("logical_option_parts",
			[]*cel.Type{node, cel.StringType, cel.StringType, cel.StringType, cel.StringType, cel.StringType, cel.IntType},
			cel.ListType(cel.ObjectType("analyze.CLIOption")), cel.FunctionBinding(func(args ...ref.Val) ref.Val {
				n := args[0].Value().(*analyze.LogicalNode)
				opts, known := n.OptionParts(string(args[1].(types.String)), string(args[2].(types.String)),
					string(args[3].(types.String)), string(args[4].(types.String)), string(args[5].(types.String)),
					int64(args[6].(types.Int)))
				if !known {
					return types.NewUnknown(0, nil)
				}
				return env.CELTypeAdapter().NativeToValue(opts)
			}))),
		cel.Function("walk",
			cel.MemberOverload("logical_tree_walk", []*cel.Type{cel.ObjectType(logicalTreeType), cel.IntType, cel.BoolType}, list, walk),
			cel.MemberOverload("logical_node_walk", []*cel.Type{node, cel.IntType, cel.BoolType}, list, walk)),
		cel.Function("descendants", cel.MemberOverload("logical_descendants", []*cel.Type{node, cel.IntType},
			cel.ListType(node), cel.BinaryBinding(func(value, depth ref.Val) ref.Val {
				n := value.Value().(*analyze.LogicalNode)
				limit := int64(depth.(types.Int))
				if limit < 1 || limit > 8 {
					return types.NewErr("descendant depth must be 1..8")
				}
				children, complete := n.Descendants(limit)
				if !complete {
					return types.NewUnknown(0, nil)
				}
				return env.CELTypeAdapter().NativeToValue(children)
			}))),
	)
}

func (p logicalProvider) NewValue(name string, fields map[string]ref.Val) ref.Val {
	if name == logicalNodeType || name == logicalTreeType {
		return types.NewErr("logical shell tree values are read-only")
	}
	return p.Provider.NewValue(name, fields)
}

func (p logicalProvider) FindStructFieldType(name, field string) (*types.FieldType, bool) {
	base, ok := p.Provider.FindStructFieldType(name, field)
	if !ok || (name != logicalNodeType && name != logicalTreeType) {
		return base, ok
	}
	out := *base
	out.GetFrom = func(value any) (any, error) {
		result, err := base.GetFrom(value)
		if err != nil {
			return result, err
		}
		switch n := value.(type) {
		case *analyze.LogicalNode:
			if !n.FieldKnown(field) {
				n.Observe(field, nil)
				return types.NewUnknown(0, nil), nil
			}
			n.Observe(field, result)
		case *analyze.LogicalTree:
			n.ObserveField(field, result)
		}
		return result, nil
	}
	return &out, true
}

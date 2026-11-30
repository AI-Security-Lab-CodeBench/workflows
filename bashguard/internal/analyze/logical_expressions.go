package analyze

import "mvdan.cc/sh/v3/syntax"

func (b logicalBuilder) assignments(assigns []*syntax.Assign) []*LogicalNode {
	nodes := make([]*LogicalNode, 0, len(assigns))
	for _, assign := range assigns {
		node := &LogicalNode{
			Kind: "Assignment", origin: assign, Append: assign.Append,
			Parts: b.wordList(assign.Value), Index: b.expression(assign.Index),
		}
		if assign.Array != nil {
			for _, elem := range assign.Array.Elems {
				node.Elements = append(node.Elements, &LogicalNode{
					Kind: "ArrayElement", origin: elem, Parts: b.wordList(elem.Value), Index: b.expression(elem.Index),
				})
			}
		}
		nodes = append(nodes, node)
	}
	return nodes
}

func (b logicalBuilder) parameter(node *LogicalNode, p *syntax.ParamExp) {
	node.Kind, node.Operator, node.Index = "ParameterExpansion", Operator(p), b.expression(p.Index)
	switch {
	case p.Exp != nil:
		node.Parts = b.wordList(p.Exp.Word)
	case p.Repl != nil:
		node.Left, node.Right = b.wordList(p.Repl.Orig), b.wordList(p.Repl.With)
	case p.Slice != nil:
		node.Left, node.Right = b.expression(p.Slice.Offset), b.expression(p.Slice.Length)
	}
}

func (b logicalBuilder) expression(expr syntax.Node) []*LogicalNode {
	if expr == nil {
		return nil
	}
	node := &LogicalNode{origin: expr}
	switch e := expr.(type) {
	case *syntax.Word:
		return b.wordList(e)
	case *syntax.BinaryArithm:
		node.Kind, node.Operator = "BinaryExpression", e.Op.String()
		node.Left, node.Right = b.expression(e.X), b.expression(e.Y)
	case *syntax.BinaryTest:
		node.Kind, node.Operator = "BinaryExpression", e.Op.String()
		node.Left, node.Right = b.expression(e.X), b.expression(e.Y)
	case *syntax.UnaryArithm:
		node.Kind, node.Operator, node.Postfix = "UnaryExpression", e.Op.String(), e.Post
		node.Operands = b.expression(e.X)
	case *syntax.UnaryTest:
		node.Kind, node.Operator, node.Operands = "UnaryExpression", e.Op.String(), b.expression(e.X)
	case *syntax.ParenArithm:
		node.Kind, node.Operands = "ParenthesizedExpression", b.expression(e.X)
	case *syntax.ParenTest:
		node.Kind, node.Operands = "ParenthesizedExpression", b.expression(e.X)
	default:
		node.Kind, node.Opaque = "Opaque", true
	}
	return []*LogicalNode{node}
}

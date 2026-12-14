package analyze

import (
	"reflect"
	"slices"
	"strconv"
	"strings"

	"mvdan.cc/sh/v3/syntax"
)

const LogicalVersion = 4

type LogicalTree struct {
	Statements        []*LogicalNode
	TopLevelPipelines []*LogicalNode
	DirectPipeline    *LogicalNode
	read              func(string, string, any)
}

// Only structural facts and approved program names are exported to CEL.
// BodyCalls, LastStage, From and To are aliases, not additional children.
type LogicalNode struct {
	Kind, Operator, Program, Fd, PublicFlag, PublicToken string
	PathLayout                                           string
	PublicPathTail                                       string
	LexicalClass                                         string
	Descriptor                                           int64
	Static, DefaultStdinRead, Negated, Background        bool
	Coprocess, Disown, Opaque                            bool
	HttpResponseBodyStdout, ShellSourceStdin             bool
	Direct, ConnectsStdoutToStdin, HttpBodyToShell       bool
	Append, Postfix                                      bool
	Stages, Links, Body, Args, Parts, Redirects          []*LogicalNode
	Assignments, Condition, Then, Else, Left, Right      []*LogicalNode
	Target, HereDocument, Head, BodyCalls                []*LogicalNode
	Branches, Patterns, Operands, Index, Elements        []*LogicalNode
	Init, Update                                         []*LogicalNode
	LastStage, From, To                                  *LogicalNode

	origin       syntax.Node
	path         string
	read         func(string, string, any)
	ordinaryCall bool
	words        []Word
	cliLiteral   string
	cliStatic    bool
	tagged       *TaggedWord
}

func (n *LogicalNode) Observe(field string, value any) {
	if n.read != nil {
		n.read(n.path, field, value)
	}
}

func (t *LogicalTree) ObserveField(field string, value any) {
	if t.read != nil {
		t.read("tree", field, value)
	}
}

func buildLogical(doc Document) *LogicalTree {
	calls := make(map[int]Call)
	for _, call := range doc.Calls {
		calls[call.Start] = call
	}
	b := logicalBuilder{calls, doc.Source}
	tree := &LogicalTree{Statements: b.statements(doc.Tree.Stmts)}
	for _, stmt := range tree.Statements {
		if stmt.Kind == "Pipeline" {
			tree.TopLevelPipelines = append(tree.TopLevelPipelines, stmt)
		}
	}
	if len(tree.Statements) == 1 && tree.Statements[0].Direct {
		tree.DirectPipeline = tree.Statements[0]
	}
	return tree
}

type logicalBuilder struct {
	calls  map[int]Call
	source string
}

func (b logicalBuilder) statements(stmts []*syntax.Stmt) []*LogicalNode {
	nodes := make([]*LogicalNode, 0, len(stmts))
	for _, stmt := range stmts {
		nodes = append(nodes, b.statement(stmt))
	}
	return nodes
}

func (b logicalBuilder) statement(stmt *syntax.Stmt) *LogicalNode {
	node := &LogicalNode{origin: stmt, Negated: stmt.Negated, Background: stmt.Background,
		Coprocess: stmt.Coprocess, Disown: stmt.Disown}
	for _, redirect := range stmt.Redirs {
		r := &LogicalNode{Kind: "Redirect", Operator: redirect.Op.String(), origin: redirect, Fd: "dynamic", Descriptor: -1}
		if redirect.N == nil {
			r.Fd = "default"
			r.DefaultStdinRead = redirect.Op == syntax.RdrIn
		} else if number, err := strconv.ParseUint(redirect.N.Value, 10, 32); err == nil {
			r.Fd, r.Descriptor = "explicit", int64(number)
		}
		r.Target = b.wordList(redirect.Word)
		r.HereDocument = b.wordList(redirect.Hdoc)
		node.Redirects = append(node.Redirects, r)
	}
	switch cmd := stmt.Cmd.(type) {
	case nil:
		node.Kind = "RedirectOnly"
	case *syntax.CallExpr:
		node.Kind = "Call"
		node.ordinaryCall = ordinaryPipelineCall(stmt)
		call := b.calls[int(cmd.Pos().Offset())]
		if len(call.Words) > 0 {
			node.cliLiteral, node.cliStatic = call.Words[0].Value, call.Words[0].Static
		}
		if node.ordinaryCall {
			node.words = call.Words
			facts := pipelineCallFacts(call)
			node.HttpResponseBodyStdout, node.ShellSourceStdin = facts.HttpResponseBodyStdout, facts.ShellSourceStdin
		}
		if len(cmd.Args) > 0 {
			if len(call.Words) > 0 && call.Words[0].Static &&
				!strings.HasPrefix(call.Words[0].Value, "-") && PublicToken(call.Words[0].Value) {
				node.Program = call.Words[0].Value
			}
			node.Head = b.wordList(cmd.Args[0])
			for _, arg := range cmd.Args[1:] {
				node.Args = append(node.Args, b.word(arg, true))
			}
		}
		node.Assignments = b.assignments(cmd.Assigns)
	case *syntax.BinaryCmd:
		if isPipe(cmd) {
			node.Kind = "Pipeline"
			b.flatten(node, cmd)
			node.LastStage = node.Stages[len(node.Stages)-1]
			for i, link := range node.Links {
				link.From, link.To = node.Stages[i], node.Stages[i+1]
				link.ConnectsStdoutToStdin = link.Operator == "|" && link.From.ordinaryCall && link.To.ordinaryCall
				link.HttpBodyToShell = link.ConnectsStdoutToStdin &&
					link.From.HttpResponseBodyStdout && link.To.ShellSourceStdin
			}
			node.Direct = len(node.Links) == 1 && unmodifiedStatement(stmt) && node.Links[0].ConnectsStdoutToStdin
		} else {
			node.Kind, node.Operator = "Conditional", cmd.Op.String()
			node.Left, node.Right = b.statements([]*syntax.Stmt{cmd.X}), b.statements([]*syntax.Stmt{cmd.Y})
		}
	case *syntax.Subshell:
		node.Kind, node.Body = "Subshell", b.statements(cmd.Stmts)
	case *syntax.Block:
		node.Kind, node.Body = "Group", b.statements(cmd.Stmts)
	case *syntax.FuncDecl:
		node.Kind, node.Body = "Function", b.statements([]*syntax.Stmt{cmd.Body})
	case *syntax.IfClause:
		b.branch(node, cmd)
	case *syntax.WhileClause:
		node.Kind = "While"
		if cmd.Until {
			node.Kind = "Until"
		}
		node.Condition, node.Body = b.statements(cmd.Cond), b.statements(cmd.Do)
	case *syntax.ForClause:
		node.Kind, node.Body = "For", b.statements(cmd.Do)
		switch loop := cmd.Loop.(type) {
		case *syntax.WordIter:
			for _, item := range loop.Items {
				node.Args = append(node.Args, b.word(item, false))
			}
		case *syntax.CStyleLoop:
			node.Init, node.Condition, node.Update = b.expression(loop.Init), b.expression(loop.Cond), b.expression(loop.Post)
		default:
			node.Opaque = true
		}
	case *syntax.CaseClause:
		node.Kind, node.Operands = "Case", b.wordList(cmd.Word)
		for _, item := range cmd.Items {
			arm := &LogicalNode{Kind: "CaseArm", Operator: item.Op.String(), origin: item, Body: b.statements(item.Stmts)}
			for _, pattern := range item.Patterns {
				arm.Patterns = append(arm.Patterns, b.word(pattern, false))
			}
			arm.indexBodyCalls()
			node.Branches = append(node.Branches, arm)
		}
	case *syntax.DeclClause:
		node.Kind, node.Program, node.Assignments = "Declaration", cmd.Variant.Value, b.assignments(cmd.Args)
	case *syntax.TestClause:
		node.Kind, node.Condition = "Test", b.expression(cmd.X)
	case *syntax.ArithmCmd:
		node.Kind, node.Operands = "Arithmetic", b.expression(cmd.X)
	case *syntax.LetClause:
		node.Kind, node.Program = "Arithmetic", "let"
		for _, arg := range cmd.Exprs {
			node.Operands = append(node.Operands, b.expression(arg)...)
		}
	case *syntax.TimeClause:
		node.Kind = "Time"
		if cmd.Stmt != nil {
			node.Body = b.statements([]*syntax.Stmt{cmd.Stmt})
		}
	case *syntax.CoprocClause:
		node.Kind, node.Body = "Coproc", b.statements([]*syntax.Stmt{cmd.Stmt})
	default:
		node.Kind, node.Opaque = "Opaque", true
	}
	node.indexBodyCalls()
	return node
}

func (n *LogicalNode) indexBodyCalls() {
	for _, child := range n.Body {
		if child.Kind == "Call" {
			n.BodyCalls = append(n.BodyCalls, child)
		}
	}
}

func (b logicalBuilder) branch(node *LogicalNode, cmd *syntax.IfClause) {
	node.Kind = "If"
	node.Condition, node.Then = b.statements(cmd.Cond), b.statements(cmd.Then)
	if cmd.Else != nil {
		if len(cmd.Else.Cond) == 0 {
			node.Else = b.statements(cmd.Else.Then)
		} else {
			next := &LogicalNode{origin: cmd.Else}
			b.branch(next, cmd.Else)
			node.Else = []*LogicalNode{next}
		}
	}
}

func isPipe(cmd *syntax.BinaryCmd) bool {
	return cmd.Op == syntax.Pipe || cmd.Op == syntax.PipeAll
}

func (b logicalBuilder) flatten(node *LogicalNode, pipe *syntax.BinaryCmd) {
	for i, side := range []*syntax.Stmt{pipe.X, pipe.Y} {
		if i != 0 {
			node.Links = append(node.Links, &LogicalNode{Kind: "PipeLink", Operator: pipe.Op.String(), origin: pipe})
		}
		if child, ok := side.Cmd.(*syntax.BinaryCmd); ok && isPipe(child) && unmodifiedStatement(side) {
			b.flatten(node, child)
		} else {
			node.Stages = append(node.Stages, b.statement(side))
		}
	}
}

func (b logicalBuilder) wordList(word *syntax.Word) []*LogicalNode {
	if word == nil {
		return nil
	}
	return []*LogicalNode{b.word(word, false)}
}

func (b logicalBuilder) word(word *syntax.Word, argument bool) *LogicalNode {
	from, to := int(word.Pos().Offset()), int(word.End().Offset())
	node := &LogicalNode{Kind: "Word", origin: word, Parts: b.parts(word.Parts)}
	if from <= to && to <= len(b.source) {
		value, static := staticWord(word, b.source[from:to])
		node.Static = static
		if argument && static {
			node.cliStatic = true
			node.tagged = taggedWord(value)
			node.cliLiteral = value
			node.PathLayout = pathLayout(value)
			node.PublicPathTail = publicPathTail(value)
			node.LexicalClass = lexicalClass(value)
		}
		if argument && static && PublicToken(value) {
			node.PublicToken = value
			if strings.HasPrefix(value, "-") {
				node.PublicFlag = value
			}
		}
	}
	return node
}

func (b logicalBuilder) parts(parts []syntax.WordPart) []*LogicalNode {
	nodes := make([]*LogicalNode, 0, len(parts))
	for _, part := range parts {
		node := &LogicalNode{origin: part}
		switch p := part.(type) {
		case *syntax.Lit:
			node.Kind = "Literal"
		case *syntax.SglQuoted:
			node.Kind = "SingleQuoted"
		case *syntax.DblQuoted:
			node.Kind, node.Parts = "DoubleQuoted", b.parts(p.Parts)
		case *syntax.CmdSubst:
			node.Kind, node.Body = "CommandSubstitution", b.statements(p.Stmts)
		case *syntax.ProcSubst:
			node.Kind, node.Operator, node.Body = "ProcessSubstitution", p.Op.String(), b.statements(p.Stmts)
		case *syntax.ParamExp:
			b.parameter(node, p)
		case *syntax.ArithmExp:
			node.Kind, node.Operands = "ArithmeticExpansion", b.expression(p.X)
		case *syntax.ExtGlob:
			node.Kind, node.Operator = "ExtendedGlob", p.Op.String()
		default:
			node.Kind, node.Opaque = "Opaque", true
		}
		node.indexBodyCalls()
		nodes = append(nodes, node)
	}
	return nodes
}

// LogicalChildren visits owned edges only; aliases never create duplicate visits.
func LogicalChildren(value any, visit func(string, []*LogicalNode)) {
	reflected := reflect.ValueOf(value).Elem()
	for _, field := range reflect.VisibleFields(reflected.Type()) {
		if field.Name == "TopLevelPipelines" || field.Name == "BodyCalls" || field.Type != reflect.TypeFor[[]*LogicalNode]() {
			continue
		}
		if node, ok := value.(*LogicalNode); ok && !node.FieldKnown(field.Name) {
			continue
		}
		visit(field.Name, reflected.FieldByIndex(field.Index).Interface().([]*LogicalNode))
	}
}

func (t *LogicalTree) Observe(read func(string, string, any)) {
	t.read = read
	var index func(string, any)
	index = func(path string, value any) {
		if node, ok := value.(*LogicalNode); ok {
			node.path, node.read = path, read
		}
		LogicalChildren(value, func(edge string, children []*LogicalNode) {
			for i, child := range children {
				childPath := ""
				if path != "" && len(path) <= 500 {
					childPath = path + "." + edge + "[" + strconv.Itoa(i) + "]"
				}
				index(childPath, child)
			}
		})
	}
	index("tree", t)
}

func (n *LogicalNode) FieldKnown(field string) bool {
	switch field {
	case "PathLayout", "PublicPathTail", "LexicalClass":
		return n.Kind == "Word" && n.cliStatic
	case "Program":
		return n.Program != ""
	case "PublicFlag":
		return n.PublicFlag != ""
	case "PublicToken":
		return n.PublicToken != ""
	case "HttpResponseBodyStdout":
		return n.HttpResponseBodyStdout || n.ordinaryCall && n.Program != "" && n.Program != "curl" && n.Program != "wget"
	case "ShellSourceStdin":
		return n.ShellSourceStdin || n.ordinaryCall && n.Program != "" && n.Program != "bash"
	case "Body", "BodyCalls":
		return !n.Opaque || n.Kind == "For"
	case "Args", "Parts", "Condition", "Then", "Else", "Left", "Right",
		"Branches", "Patterns", "Operands", "Index", "Elements", "Init", "Update":
		return !n.Opaque
	default:
		return true
	}
}

func (n *LogicalNode) Descendants(depth int64) ([]*LogicalNode, bool) {
	return walkOwned(n, depth, false, 128)
}

func (n *LogicalNode) Walk(depth int64, crossScopes bool) ([]*LogicalNode, bool) {
	return walkOwned(n, depth, crossScopes, 512)
}

func (t *LogicalTree) Walk(depth int64, crossScopes bool) ([]*LogicalNode, bool) {
	return walkOwned(t, depth, crossScopes, 512)
}

func walkOwned(root any, depth int64, crossScopes bool, limit int) ([]*LogicalNode, bool) {
	var result []*LogicalNode
	complete := true
	var visit func(any, int64)
	visit = func(node any, left int64) {
		if !complete {
			return
		}
		if n, ok := node.(*LogicalNode); ok && n.Opaque {
			complete = false
			return
		}
		if left == 0 {
			return
		}
		LogicalChildren(node, func(_ string, children []*LogicalNode) {
			for _, child := range children {
				if !complete || len(result) >= limit {
					complete = false
					return
				}
				result = append(result, child)
				if crossScopes || !slices.Contains([]string{"Subshell", "Function", "CommandSubstitution", "ProcessSubstitution", "Coproc"}, child.Kind) {
					visit(child, left-1)
				}
			}
		})
	}
	visit(root, depth)
	return result, complete
}

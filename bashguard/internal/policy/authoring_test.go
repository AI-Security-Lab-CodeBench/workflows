package policy

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

const redirectOwner = `tree.TopLevelPipelines.exists(pipe,
  pipe.LastStage.BodyCalls.exists(call,
	    call.Program == 'wc' && call.Redirects.exists(r, r.DefaultStdinRead)))`

func TestLearnedVersionAllowRequiresExactSimpleShape(t *testing.T) {
	if _, err := CompilePreview(`argv == ['zrok', 'version']`, "simple"); err != nil {
		t.Fatal(err)
	}
	bundle, err := json.Marshal(Bundle{Version: 1, Rules: []Rule{{
		ID: "zrok-version", Scope: "simple", When: `argv[0] == 'zrok'`, CaptureGuarded: true,
		CaptureAllowShapes: [][]string{{"zrok", "version"}},
		Labels:             Labels{Category: "CAT-3", Risk: "CAT-3.1", Severity: "low", Action: "allow"},
		Rationale:          "Recognize only the exact local version display.",
		Sources:            []string{"https://example.test/version"},
	}}})
	if err != nil {
		t.Fatal(err)
	}
	engine, err := Compile(bundle)
	if err != nil {
		t.Fatal(err)
	}
	for _, command := range []string{
		"zrok version", "zrok version --help", "zrok status", "zrok \"$mode\"", "zrok version > log",
	} {
		got, err := engine.ClassifyWithDiagnostics(t.Context(), command, Context{})
		if err != nil || (got.Status == "matched") != (command == "zrok version") {
			t.Errorf("%s: got %+v, %v", command, got, err)
		}
	}
}

func TestDirectPipelineLegacyProjection(t *testing.T) {
	preview, err := CompilePreview(`has(tree.DirectPipeline) == pipeline.Direct && has(tree.DirectPipeline)`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for command, expected := range map[string]string{
		"cat | wc -l": "match", "cat && wc -l": "no_match", ":\ncat | wc -l": "no_match",
		"cat |& wc -l": "no_match", "cat | wc -l &": "no_match", "cat | (wc -l)": "no_match",
		"cat | wc -l < input": "no_match",
	} {
		got, err := preview.Evaluate(t.Context(), command, Context{})
		if err != nil || got.Status != expected {
			t.Errorf("%s: got %+v, %v; want %s", command, got, err, expected)
		}
	}
}

func TestLogicalPreviewAndEvaluationAgree(t *testing.T) {
	preview, err := CompilePreview(redirectOwner, "ast")
	if err != nil {
		t.Fatal(err)
	}
	bundle, err := json.Marshal(Bundle{Version: 1, Rules: []Rule{{
		ID: "redirect-owner", Scope: "ast", When: redirectOwner, CaptureGuarded: true,
		Labels:    Labels{Category: "CAT-3", Risk: "CAT-3.1", Severity: "low", Action: "ask"},
		Rationale: "Synthetic structural fixture.", Sources: []string{"https://example.test/syntax"},
	}}})
	if err != nil {
		t.Fatal(err)
	}
	engine, err := Compile(bundle)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		command, expected string
	}{
		{`cat notes | (wc -l < sample)`, "match"},
		{`cat notes | (wc -l) < sample`, "no_match"},
		{`(cat notes < sample) | wc -l`, "no_match"},
		{`cat notes | (wc -l 0< sample)`, "no_match"},
		{`printf '%s' 'cat notes | (wc -l < sample)'`, "no_match"},
		{`cat notes | ("$tool" -l < sample)`, "insufficient"},
	} {
		t.Run(tc.command, func(t *testing.T) {
			result, err := preview.Evaluate(t.Context(), tc.command, Context{})
			if err != nil || result.Status != tc.expected {
				t.Fatalf("preview = %+v, %v; want %s", result, err, tc.expected)
			}
			classified, err := engine.ClassifyWithDiagnostics(t.Context(), tc.command, Context{})
			if err != nil || (classified.Status == "matched") != (tc.expected == "match") ||
				slices.Contains(classified.Reasons, "insufficient_tree_evidence") != (tc.expected == "insufficient") {
				t.Fatalf("classification = %+v, %v", classified, err)
			}
			if tc.expected == "match" && !slices.ContainsFunc(result.Reads, func(read TreeRead) bool {
				return read.NodePath == "tree.Statements[0].Stages[1].Body[0].Redirects[0]" &&
					read.Field == "DefaultStdinRead" && read.Value == true
			}) {
				t.Fatalf("missing redirect witness: %+v", result.Reads)
			}
		})
	}
}

func TestLogicalNamedChildrenAndBoundaries(t *testing.T) {
	source := `cat private-canary |& (wc -l < private-input) | printf '%s' "pre$(pwd)"`
	view, err := Inspect(source, "tree.TopLevelPipelines[0]")
	if err != nil || view.Kind != "Pipeline" {
		t.Fatalf("pipeline inspection = %+v, %v", view, err)
	}
	for field, expected := range map[string]any{"Stages": 3, "Links": 2, "LastStage": "Call"} {
		if !slices.ContainsFunc(view.Fields, func(v TreeField) bool {
			return v.Name == field && v.Value == expected
		}) {
			t.Fatalf("wrong %s: %+v", field, view.Fields)
		}
	}
	if _, err := Inspect(source, "tree.TopLevelPipelines[0].LastStage[1]"); err == nil {
		t.Fatal("an index on a singular child was accepted")
	}
	substitution, err := Inspect(source, "tree.TopLevelPipelines[0].LastStage.Args[1].Parts[0].Parts[1]")
	if err != nil || substitution.Kind != "CommandSubstitution" {
		t.Fatalf("substitution = %+v, %v", substitution, err)
	}
	link, err := Inspect(source, "tree.TopLevelPipelines[0].Links[0]")
	if err != nil || !slices.ContainsFunc(link.Fields, func(v TreeField) bool {
		return v.Name == "Operator" && v.Value == "|&"
	}) {
		t.Fatalf("pipe operator = %+v, %v", link, err)
	}
	if encoded, err := json.Marshal([]Inspection{view, substitution, link}); err != nil ||
		strings.Contains(string(encoded), "private-") {
		t.Fatalf("unexpected inspection data: %s, %v", encoded, err)
	}
	program, err := CompilePreview(`tree.TopLevelPipelines.exists(p,
		p.descendants(4).exists(n, n.Kind == 'Call' && n.Program == 'wc'))`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	result, err := program.Evaluate(t.Context(), `cat notes | (wc -l) | cat`, Context{})
	if err != nil || result.Status != "no_match" {
		t.Fatalf("search crossed a subshell: %+v, %v", result, err)
	}
}

func TestUnknownAndShortCircuit(t *testing.T) {
	preview, err := CompilePreview(`false && tree.Statements[999].Opaque`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	result, err := preview.Evaluate(t.Context(), `cat notes`, Context{})
	if err != nil || result.Status != "no_match" ||
		!slices.ContainsFunc(result.Clauses, func(c Clause) bool { return c.Result == "not_evaluated" }) {
		t.Fatalf("short circuit = %+v, %v", result, err)
	}
	_, err = CompilePreview(`tree.Statements.exists(s, s.Redirections.size() > 0)`, "ast")
	if err == nil || !strings.Contains(err.Error(), "LogicalNode fields:") ||
		!strings.Contains(err.Error(), "Redirects") {
		t.Fatalf("field diagnostic = %v", err)
	}
}

func TestLogicalWordAndBranchScopes(t *testing.T) {
	when := `tree.Statements.exists(s, s.Kind == 'If' &&
		s.Condition.exists(c, c.Program == 'true') &&
		s.Then.exists(c, c.Program == 'printf' && c.Args.exists(a,
			a.Parts.exists(q, q.Kind == 'DoubleQuoted' && q.Parts.exists(p,
				p.Kind == 'CommandSubstitution' && p.Body.exists(inner, inner.Program == 'pwd'))))))`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ source, expected string }{
		{`if true; then printf '%s' "pre$(pwd)"; fi`, "match"},
		{`if true; then printf '%s' 'pre$(pwd)'; fi`, "no_match"},
		{`if true; then printf '%s' nope; else printf '%s' "pre$(pwd)"; fi`, "no_match"},
	} {
		result, err := preview.Evaluate(t.Context(), tc.source, Context{})
		if err != nil || result.Status != tc.expected {
			t.Fatalf("%s: %+v, %v; want %s", tc.source, result, err, tc.expected)
		}
	}
}

func TestTruncatedDescendantsAreNotEmpty(t *testing.T) {
	preview, err := CompilePreview(`tree.Statements[0].descendants(1).size() == 0`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	result, err := preview.Evaluate(t.Context(), "printf "+strings.Repeat(" word", 140), Context{})
	if err != nil || result.Status != "insufficient" {
		t.Fatalf("bounded walk = %+v, %v", result, err)
	}
	result, err = preview.Evaluate(t.Context(), `[[ -n x ]]`, Context{})
	if err != nil || result.Status != "no_match" {
		t.Fatalf("parsed test has a condition = %+v, %v", result, err)
	}
	view, err := Inspect("printf "+strings.Repeat(" word", 140), "tree.Statements[0]")
	if err != nil || !slices.ContainsFunc(view.Fields, func(field TreeField) bool {
		return field.Name == "Args" && field.Value == 140 && len(field.Children) == 8
	}) {
		t.Fatalf("paged child list is incomplete or mislabeled: %+v, %v", view, err)
	}
}

func TestWalkThroughBashExpressions(t *testing.T) {
	for _, tc := range []struct {
		command, when string
	}{
		{
			`case "$choice" in yes) printf '%s' "${name:-$(zrok version)}";; esac`,
			`tree.walk(16, true).exists(n, n.Kind == 'Call' && n.Program == 'zrok' &&
				n.Args.exists(a, a.PublicToken == 'version'))`,
		},
		{
			`declare -a a=([0]="$(pwd)")`,
			`tree.Statements[0].Assignments.exists(a, a.Elements.exists(e, e.Index.size() == 1 &&
				e.walk(9, true).exists(n, n.Kind == 'Call' && n.Program == 'pwd')))`,
		},
		{
			`for ((i=0; i<2; i++)); do [[ -n "$(pwd)" ]]; done`,
			`tree.Statements[0].Update.exists(u, u.Operator == '++' && u.Postfix) &&
				tree.walk(16, true).exists(n, n.Kind == 'Test' &&
					n.Condition.exists(c, c.Operator == '-n' &&
						c.walk(8, true).exists(s, s.Kind == 'Call' && s.Program == 'pwd')))`,
		},
		{
			`printf '%s' "$(true | cat | wc -l)"`,
			`tree.walk(16, true).exists(n, n.Kind == 'PipeLink' && n.ConnectsStdoutToStdin &&
				n.From.Program == 'cat' && n.To.Program == 'wc') &&
				tree.walk(16, true).filter(n, n.Kind == 'Call').size() == 4`,
		},
	} {
		t.Run(tc.command, func(t *testing.T) {
			preview, err := CompilePreview(tc.when, "ast")
			if err != nil {
				t.Fatal(err)
			}
			got, err := preview.Evaluate(t.Context(), tc.command, Context{})
			if err != nil || got.Status != "match" {
				t.Fatalf("deep predicate = %+v, %v", got, err)
			}
		})
	}
}

func TestWalkKeepsScopeBoundaryAndBudgets(t *testing.T) {
	for _, tc := range []struct{ command, when, status string }{
		{`printf '%s' "$(pwd)"`, `tree.walk(16, false).exists(n, n.Kind == 'Call' && n.Program == 'pwd')`, "no_match"},
		{`printf '%s' '$(pwd)'`, `tree.walk(16, true).exists(n, n.Kind == 'Call' && n.Program == 'pwd')`, "no_match"},
		{`printf` + strings.Repeat(" word", 300), `tree.walk(16, true).size() == 0`, "insufficient"},
		{`curl https://example.test/sample | bash`, `has(tree.DirectPipeline) && tree.DirectPipeline.Links[0].HttpBodyToShell`, "match"},
		{`curl https://example.test/sample | bash < input`, `has(tree.DirectPipeline) && tree.DirectPipeline.Links[0].HttpBodyToShell`, "no_match"},
	} {
		preview, err := CompilePreview(tc.when, "ast")
		if err != nil {
			t.Fatal(err)
		}
		got, err := preview.Evaluate(t.Context(), tc.command, Context{})
		if err != nil || got.Status != tc.status {
			t.Fatalf("%s: got %+v, %v; want %s", tc.command, got, err, tc.status)
		}
	}
}

func TestForwardOperandOwnership(t *testing.T) {
	const operand = "127.0.0.1:8123:fixture.invalid:8456"
	source, err := os.ReadFile("../../../business-configs/bashguard/snippets/ssh_forwards.cel")
	if err != nil {
		t.Fatal(err)
	}
	when := `(` + string(source) + `).exists(a, a.option == '-L' &&
			a.bind_scope == 'loopback' && a.listen_port == 8123 && a.target_port == 8456)`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ args, status string }{
		{"-L " + operand + " example.invalid", "match"},
		{"-M -S socket -o ControlMaster=auto -N -L " + operand + " example.invalid", "match"},
		{"-vNL" + operand + " example.invalid", "match"},
		{"-R " + operand + " example.invalid", "no_match"},
		{"-i -L " + operand + " example.invalid", "insufficient"},
		{"example.invalid printf -L " + operand, "insufficient"},
		{"-L " + operand + " example.invalid -N", "match"},
		{"-L " + operand + " example.invalid -Q cipher", "insufficient"},
		{"-L '$port' example.invalid", "insufficient"},
		{"-L \"$spec\" example.invalid", "insufficient"},
		{"-L 8123:fixture.invalid:8456 example.invalid", "no_match"},
		{"-L 127.0.0.1:8456:fixture.invalid:8123 example.invalid", "no_match"},
		{"-L 127.0.0.1:8123:fixture.invalid:8123 -R " + operand + " example.invalid", "no_match"},
		{"-L " + operand + " -L 65536:fixture.invalid:8456 example.invalid", "insufficient"},
	} {
		t.Run(tc.args, func(t *testing.T) {
			got, err := preview.Evaluate(t.Context(), "ssh "+tc.args, Context{})
			if err != nil || got.Status != tc.status {
				t.Fatalf("got %+v, %v; want %s", got, err, tc.status)
			}
		})
	}
}

func TestTimeoutSnippet(t *testing.T) {
	source, err := os.ReadFile("../../../business-configs/bashguard/snippets/curl_timeouts.cel")
	if err != nil {
		t.Fatal(err)
	}
	preview, err := CompilePreview(`(`+string(source)+`).exists(t, t.seconds == 7)`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for args, want := range map[string]string{
		"-fsSL --connect-timeout=7 example.invalid": "match",
		"-sSm7 example.invalid":                     "match",
		"-o 7 example.invalid":                      "no_match",
		"--max-time 0.7 example.invalid":            "insufficient",
		"--unknown 7 example.invalid":               "insufficient",
	} {
		got, err := preview.Evaluate(t.Context(), "curl "+args, Context{})
		if err != nil || got.Status != want {
			t.Errorf("%s: %s, %v; want %s", args, got.Status, err, want)
		}
	}
}

func TestDataDefinedGrammar(t *testing.T) {
	const when = `tree.Statements[0].optionParts('paperbench','-q','--length','','',1)
		.exists(o, o.Flag == '--length' && o.Fields[0].Number == 3)`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	got, err := preview.Evaluate(t.Context(), "paperbench -q --length=3 document", Context{})
	if err != nil || got.Status != "match" {
		t.Fatalf("%s, %v", got.Status, err)
	}
	for _, command := range []string{"paperbench -q-length=3 document", "paperbench --length=3 document --"} {
		got, err := preview.Evaluate(t.Context(), command, Context{})
		if err != nil || got.Status != "insufficient" {
			t.Errorf("%s: %s, %v; want insufficient", command, got.Status, err)
		}
	}
	for _, invalid := range []string{
		`argv[1] in {'private_operand': 1}`,
		`tree.Statements[0].optionParts(argv[0], '', '-x', '', '', 1).size() > 0`,
	} {
		if _, err := CompilePreview(invalid, "ast"); err == nil {
			t.Fatalf("unrestricted operand probe: %s", invalid)
		}
	}
}

func TestCLISpellingOwnership(t *testing.T) {
	const when = `tree.Statements.exists(c, c.cliIs('reporter') &&
		c.Args.exists(a, a.cliIs('--summary')))`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for cmd, want := range map[string]string{
		"reporter '--summary' > result": "match",
		"echo reporter --summary":       "no_match",
		"reporter --sum":                "no_match",
		"reporter \"$selector\"":        "insufficient",
	} {
		got, err := preview.Evaluate(t.Context(), cmd, Context{})
		if err != nil || got.Status != want {
			t.Errorf("%s: %s (%v); want %s", cmd, got.Status, err, want)
		}
	}
	// A string allowed for an executable comparison is never an operand oracle.
	preview, err = CompilePreview(`tree.Statements[0].Args.exists(a, a.cliIs('confidential'))`, "ast")
	if err != nil {
		t.Fatal(err)
	}
	result, err := preview.Evaluate(t.Context(), "echo confidential", Context{})
	if err != nil || result.Status != "no_match" {
		t.Fatalf("private operand comparison: %s, %v", result.Status, err)
	}
	for _, invalid := range []string{
		`tree.Statements[0].cliIs(argv[0])`,
		`tree.Statements[0].Args[0].cliIs('/private/path')`,
		`tree.Statements[0].cliIs('secret') && argv.size() > 0`,
	} {
		if _, err := CompilePreview(invalid, "ast"); err == nil {
			t.Fatalf("accepted unrestricted literal probe %s", invalid)
		}
	}
}

func TestTaggedPublicOperand(t *testing.T) {
	const when = `tree.Statements[0].Args.exists(a, a.taggedIs('LABEL', 'sort', false))`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for cmd, want := range map[string]string{
		"printf '%s' LABEL:sort":  "match",
		"logger LABEL:sort":       "match",
		"logger LABEL:sort,extra": "no_match",
		"logger LABEL:sortish":    "no_match",
		"logger NOTE:sort":        "no_match",
		`logger "LABEL:$name"`:    "insufficient",
	} {
		got, err := preview.Evaluate(t.Context(), cmd, Context{})
		if err != nil || got.Status != want {
			t.Errorf("%s: got %s (%v); want %s", cmd, got.Status, err, want)
		}
	}
	for _, invalid := range []string{
		`tree.Statements[0].Args[0].taggedIs('LABEL','/private/fixture',false)`,
		`tree.Statements[0].Args[0].taggedIs('LABEL',argv[0],false)`,
	} {
		if _, err := CompilePreview(invalid, "ast"); err == nil {
			t.Fatalf("accepted unrestricted tagged comparison: %s", invalid)
		}
	}
}

func TestOptionPartsOnModifiedCallWithDifferentLiteralHead(t *testing.T) {
	const when = `tree.Statements[0].optionParts('reporter', '--summary', '', '', '', 0).size() > 0`
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	for cmd, want := range map[string]string{
		"reporter --summary":         "match",
		"formatter --summary > file": "no_match",
		"reporter --summary > file":  "insufficient",
		"\"$program\" --summary > f": "insufficient",
	} {
		got, err := preview.Evaluate(t.Context(), cmd, Context{})
		if err != nil || got.Status != want {
			t.Errorf("%s: got %s (%v); want %s", cmd, got.Status, err, want)
		}
	}
}

func TestPreviewKeepsNativeCostLimit(t *testing.T) {
	when := `tree.Statements[0].Args.all(a, tree.Statements[0].Args.all(b, a.Kind == b.Kind))`
	command := "printf " + strings.Repeat("word ", 140)
	env, err := predicateEnv()
	if err != nil {
		t.Fatal(err)
	}
	rule := Rule{ID: "cost-test", Scope: "ast", When: when, CaptureGuarded: true}
	compiled, _, err := compilePredicate(env, rule)
	if err != nil {
		t.Fatal(err)
	}
	engine := &Engine{rules: []compiledRule{compiled}}
	if _, err := engine.ClassifyWithDiagnostics(t.Context(), command, Context{}); err == nil ||
		!strings.Contains(err.Error(), "cost limit") {
		t.Fatalf("native cost limit = %v", err)
	}
	preview, err := CompilePreview(when, "ast")
	if err != nil {
		t.Fatal(err)
	}
	if result, err := preview.Evaluate(t.Context(), command, Context{}); err == nil || !result.ReadsTruncated {
		t.Fatalf("traced predicate passed its cost budget: %+v, %v", result, err)
	}
}

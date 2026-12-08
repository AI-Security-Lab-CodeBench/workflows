package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestLabelingUsesParsedInvocationsAndKnownOptionArity(t *testing.T) {
	input := strings.NewReader(`{
		"orch": {"values":["--profile"],"selectors":["tenant list","version"],"unrelated":["version"]},
		"echo": {"selectors":["*"]}
	}
	"sudo -u nobody env X=y orch --profile 'private profile' tenant list | echo done"
	"echo 'orch tenant list'"
	"orch --unrecognized tenant list"
	"orch --profile tenant list"
	"orch \"$operation\""
	"echo $(orch tenant list)"
	"echo(){ orch tenant list; }; echo ignored"
	"orch version"
	"orch version --profile example"
	"orch version --unknown"
	"orch version \"$options\""
	"orch version -- --literal"
	"orch tenant list --unknown"
	"orch tenant list | unknown"
	"orch tenant list |"
	`)
	var out bytes.Buffer
	if err := labelingStream(input, &out); err != nil {
		t.Fatal(err)
	}
	decoder := json.NewDecoder(&out)
	for id, expected := range [][]string{
		{"tenant list", "*"}, {"*"}, {""}, {""}, {""}, {"*", "tenant list"}, {"", ""},
		{"version"}, {"version"}, {""}, {""}, {"version"}, {"tenant list"}, {"tenant list", ""},
	} {
		var row struct {
			OperationCalls []operationCall `json:"operation_calls"`
		}
		if err := decoder.Decode(&row); err != nil {
			t.Fatal(err)
		}
		selectors := make([]string, 0, len(row.OperationCalls))
		for _, call := range row.OperationCalls {
			selectors = append(selectors, call.Selector)
			if call.Start >= call.End {
				t.Fatalf("case %d: invalid call span: %d..%d", id, call.Start, call.End)
			}
		}
		if !slices.Equal(selectors, expected) {
			t.Fatalf("case %d: got %q, want %q", id, selectors, expected)
		}
	}
	var invalid map[string]string
	if err := decoder.Decode(&invalid); err != nil || invalid["error"] != "parse" {
		t.Fatalf("invalid shell: %v, %v", invalid, err)
	}
}

func TestLabelingFindsLongestSelectorInLargeCatalog(t *testing.T) {
	selectors := []string{"tenant", "tenant inventory"}
	for index := range 20_000 {
		selectors = append(selectors, fmt.Sprintf("other service-%d", index))
	}
	var input, output bytes.Buffer
	if err := json.NewEncoder(&input).Encode(map[string]cliSelectors{"orch": {Selectors: selectors}}); err != nil {
		t.Fatal(err)
	}
	input.WriteString("\"orch tenant inventory demo\"\n")
	if err := labelingStream(&input, &output); err != nil {
		t.Fatal(err)
	}
	var row struct {
		OperationCalls []operationCall `json:"operation_calls"`
	}
	if err := json.NewDecoder(&output).Decode(&row); err != nil {
		t.Fatal(err)
	}
	if len(row.OperationCalls) != 1 || row.OperationCalls[0].Selector != "tenant inventory" {
		t.Fatalf("expected the longest match, got %+v", row.OperationCalls)
	}
}

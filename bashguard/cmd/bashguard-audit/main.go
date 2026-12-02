package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"codebench/bashguard/internal/analyze"
)

func main() {
	analysisMode := flag.Bool("analyze", false, "return native command facts instead of a syntax audit")
	flag.Parse()
	transform := func(command string) any { return analyze.AuditSyntax(command) }
	if *analysisMode {
		transform = analyzeCommand
	}
	if err := auditStream(os.Stdin, os.Stdout, transform); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func analyzeCommand(command string) any {
	doc, err := analyze.Analyze(command)
	if err != nil {
		// Parser errors can include the original source.
		code := "parse"
		var failure *analyze.Error
		if errors.As(err, &failure) {
			code = failure.Kind
		}
		return struct {
			Error string `json:"error"`
		}{code}
	}
	return struct {
		Eligible bool           `json:"eligible"`
		Reasons  []string       `json:"reasons"`
		Nodes    []analyze.Node `json:"nodes"`
		Calls    []analyze.Call `json:"calls"`
	}{doc.Eligible, doc.Reasons, doc.Nodes, doc.Calls}
}

func auditStream(in io.Reader, out io.Writer, transform func(string) any) error {
	decoder := json.NewDecoder(in)
	encoder := json.NewEncoder(out)
	for {
		var command *string
		err := decoder.Decode(&command)
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil || command == nil {
			return errors.New("audit input must be a stream of JSON strings")
		}
		if err := encoder.Encode(transform(*command)); err != nil {
			return fmt.Errorf("write command analysis: %w", err)
		}
	}
}

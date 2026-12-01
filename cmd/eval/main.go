// Command eval runs a fixed set of tasks through the local-agent MCP server
// against a real vLLM, checks the answers automatically, and writes a
// Markdown report.
//
//	go build -o bin/local-agent-mcp ./cmd/local-agent-mcp
//	go run ./cmd/eval -out eval-report.md
//
// Tasks use two corpora, copied to a temporary directory for each run:
// "nethttp" is the net/http source from the local Go installation (a
// realistic, mid-sized codebase), and "fixture" is a tiny module embedded in
// this command for test-writing tasks.
package main

import (
	"context"
	"crypto/sha256"
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

//go:embed tasks.json
var tasksJSON []byte

//go:embed all:fixture
var fixtureFS embed.FS

// Task is one evaluation case.
type Task struct {
	ID     string         `json:"id"`
	Tool   string         `json:"tool"`
	Corpus string         `json:"corpus"`
	Args   map[string]any `json:"args"`
	Check  Check          `json:"check"`
}

// Check describes how an answer is graded. Patterns are case-insensitive
// regular expressions matched against the answer (multi-line mode).
type Check struct {
	All   []string `json:"all"`   // every pattern must match
	Any   []string `json:"any"`   // at least one must match
	None  []string `json:"none"`  // none may match
	Tests string   `json:"tests"` // command that must pass after the tool ran
}

// Outcome is the result of one task.
type Outcome struct {
	Task         Task
	Pass         bool
	Reasons      []string
	Answer       string
	Confidence   string
	Steps        int
	StoppedEarly bool
	PromptTok    int64
	ComplTok     int64
	Duration     time.Duration
	FilesWritten []string
	Err          string
}

func main() {
	server := flag.String("server", "bin/local-agent-mcp", "path to the local-agent-mcp binary")
	out := flag.String("out", "eval-report.md", "Markdown report path")
	only := flag.String("only", "", "run only tasks whose id contains this text")
	keep := flag.Bool("keep", false, "keep the temporary corpus directories")
	flag.Parse()
	log.SetFlags(0)

	var tasks []Task
	if err := json.Unmarshal(tasksJSON, &tasks); err != nil {
		log.Fatal(err)
	}
	serverPath, err := filepath.Abs(*server)
	if err != nil {
		log.Fatal(err)
	}
	if _, err := os.Stat(serverPath); err != nil {
		log.Fatalf("server binary: %v (build it with: go build -o bin/local-agent-mcp ./cmd/local-agent-mcp)", err)
	}

	tmp, err := os.MkdirTemp("", "local-agent-eval-")
	if err != nil {
		log.Fatal(err)
	}
	if *keep {
		log.Printf("corpora in %s", tmp)
	} else {
		defer os.RemoveAll(tmp)
	}

	var outcomes []Outcome
	start := time.Now()
	for i, t := range tasks {
		if *only != "" && !strings.Contains(t.ID, *only) {
			continue
		}
		log.Printf("[%d/%d] %s (%s)", i+1, len(tasks), t.ID, t.Tool)
		// Fresh corpus per task so tasks cannot affect each other.
		root := filepath.Join(tmp, t.ID)
		if err := makeCorpus(t.Corpus, root); err != nil {
			log.Fatalf("corpus %s: %v", t.Corpus, err)
		}
		o := runTask(serverPath, root, t)
		status := "PASS"
		if !o.Pass {
			status = "FAIL " + strings.Join(o.Reasons, "; ")
		}
		log.Printf("    %s  confidence=%s steps=%d %.1fs", status, o.Confidence, o.Steps, o.Duration.Seconds())
		outcomes = append(outcomes, o)
	}

	report := renderReport(outcomes, time.Since(start))
	if err := os.WriteFile(*out, []byte(report), 0o644); err != nil {
		log.Fatal(err)
	}
	log.Printf("report written to %s", *out)
}

func makeCorpus(name, dst string) error {
	switch name {
	case "nethttp":
		goroot, err := exec.Command("go", "env", "GOROOT").Output()
		if err != nil {
			return fmt.Errorf("go env GOROOT: %w", err)
		}
		return copyDir(os.DirFS(filepath.Join(strings.TrimSpace(string(goroot)), "src", "net", "http")), dst)
	case "fixture":
		sub, _ := fs.Sub(fixtureFS, "fixture")
		if err := copyDir(sub, dst); err != nil {
			return err
		}
		// Stored as go.mod.txt so it does not split this repository's module.
		return os.Rename(filepath.Join(dst, "go.mod.txt"), filepath.Join(dst, "go.mod"))
	default:
		return fmt.Errorf("unknown corpus %q", name)
	}
}

func copyDir(src fs.FS, dst string) error {
	return fs.WalkDir(src, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		target := filepath.Join(dst, p)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		data, err := fs.ReadFile(src, p)
		if err != nil {
			return err
		}
		return os.WriteFile(target, data, 0o644)
	})
}

func runTask(serverPath, root string, t Task) Outcome {
	o := Outcome{Task: t}
	before := hashNonTestFiles(root)

	cmd := exec.Command(serverPath)
	cmd.Env = append(os.Environ(), "AGENT_ROOT="+root)
	cmd.Dir = root
	ctx := context.Background()
	cs, err := mcp.NewClient(&mcp.Implementation{Name: "eval", Version: "0"}, nil).
		Connect(ctx, &mcp.CommandTransport{Command: cmd}, nil)
	if err != nil {
		o.Err = err.Error()
		o.Reasons = []string{"could not start server"}
		return o
	}
	defer cs.Close()

	begin := time.Now()
	res, err := cs.CallTool(ctx, &mcp.CallToolParams{Name: t.Tool, Arguments: t.Args})
	o.Duration = time.Since(begin)
	if err != nil {
		o.Err = err.Error()
		o.Reasons = []string{"call failed"}
		return o
	}
	if res.IsError {
		o.Err = textOf(res)
		o.Reasons = []string{"tool returned an error"}
		return o
	}

	var sc struct {
		Answer           string   `json:"answer"`
		Confidence       string   `json:"confidence"`
		Steps            int      `json:"steps"`
		StoppedEarly     bool     `json:"stopped_early"`
		PromptTokens     int64    `json:"prompt_tokens"`
		CompletionTokens int64    `json:"completion_tokens"`
		FilesWritten     []string `json:"files_written"`
	}
	b, _ := json.Marshal(res.StructuredContent)
	json.Unmarshal(b, &sc)
	o.Answer, o.Confidence, o.Steps, o.StoppedEarly = sc.Answer, sc.Confidence, sc.Steps, sc.StoppedEarly
	o.PromptTok, o.ComplTok, o.FilesWritten = sc.PromptTokens, sc.CompletionTokens, sc.FilesWritten
	if o.Steps == 0 {
		o.Steps = 1 // delegate_task is a single call
	}

	o.Reasons = grade(t.Check, o.Answer)
	if t.Check.Tests != "" {
		o.Reasons = append(o.Reasons, gradeTests(root, t.Check.Tests, before, o.FilesWritten)...)
	}
	o.Pass = len(o.Reasons) == 0
	return o
}

func grade(c Check, answer string) []string {
	var reasons []string
	match := func(p string) bool {
		re, err := regexp.Compile("(?im)" + p)
		if err != nil {
			reasons = append(reasons, "bad pattern "+p)
			return false
		}
		return re.MatchString(answer)
	}
	for _, p := range c.All {
		if !match(p) {
			reasons = append(reasons, "missing /"+p+"/")
		}
	}
	if len(c.Any) > 0 {
		found := false
		for _, p := range c.Any {
			if match(p) {
				found = true
				break
			}
		}
		if !found {
			reasons = append(reasons, "none of /"+strings.Join(c.Any, "|")+"/")
		}
	}
	for _, p := range c.None {
		if match(p) {
			reasons = append(reasons, "unexpected /"+p+"/")
		}
	}
	return reasons
}

func gradeTests(root, command string, before map[string][32]byte, written []string) []string {
	var reasons []string
	tests := 0
	for _, f := range written {
		if strings.HasSuffix(f, "_test.go") {
			tests++
		}
	}
	if tests == 0 {
		reasons = append(reasons, "no test file written")
	}
	after := hashNonTestFiles(root)
	for f, h := range before {
		if after[f] != h {
			reasons = append(reasons, "modified non-test file "+f)
		}
	}
	for f := range after {
		if _, ok := before[f]; !ok {
			reasons = append(reasons, "created non-test file "+f)
		}
	}
	args := strings.Fields(command)
	cmd := exec.Command(args[0], args[1:]...)
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		reasons = append(reasons, "tests fail: "+lastLine(string(out)))
	}
	return reasons
}

func hashNonTestFiles(root string) map[string][32]byte {
	m := map[string][32]byte{}
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || strings.HasSuffix(p, "_test.go") {
			return nil
		}
		if data, err := os.ReadFile(p); err == nil {
			rel, _ := filepath.Rel(root, p)
			m[rel] = sha256.Sum256(data)
		}
		return nil
	})
	return m
}

func textOf(res *mcp.CallToolResult) string {
	var s []string
	for _, c := range res.Content {
		if t, ok := c.(*mcp.TextContent); ok {
			s = append(s, t.Text)
		}
	}
	return strings.Join(s, "\n")
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return lines[len(lines)-1]
}

package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
)

// concurrentVLLM answers every request after a delay, using reply to pick
// the assistant message, and records the most requests it saw in flight.
type concurrentVLLM struct {
	delay time.Duration
	reply func(messages []map[string]any) string // raw JSON of choices[0].message

	mu          sync.Mutex
	inFlight    int
	maxInFlight int
}

func (c *concurrentVLLM) start(t *testing.T) *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"object":"list","data":[{"id":"fake-model","object":"model","created":0,"owned_by":"vllm"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []map[string]any `json:"messages"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		c.mu.Lock()
		c.inFlight++
		c.maxInFlight = max(c.maxInFlight, c.inFlight)
		c.mu.Unlock()
		time.Sleep(c.delay)
		c.mu.Lock()
		c.inFlight--
		c.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"id":"c","object":"chat.completion","created":0,"model":"fake-model","choices":[{"index":0,"finish_reason":"stop","message":` +
			c.reply(req.Messages) + `}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	})
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

func (c *concurrentVLLM) max() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.maxInFlight
}

func parallelSession(t *testing.T, fake *concurrentVLLM, maxParallel int) (*mcp.ClientSession, string) {
	t.Helper()
	root := t.TempDir()
	for _, f := range []string{"pkg/a.go", "pkg/b.go", "other/c.go"} {
		os.MkdirAll(filepath.Join(root, filepath.Dir(f)), 0o755)
		os.WriteFile(filepath.Join(root, f), []byte("package x\n"), 0o644)
	}
	ts := fake.start(t)
	srv := New(llm.New(llm.Config{BaseURL: ts.URL + "/v1"}), Config{Root: root, AllowedCommands: []string{"echo"}, MaxSteps: 5, MaxParallel: maxParallel})
	st, ct := mcp.NewInMemoryTransports()
	ctx := context.Background()
	if _, err := srv.Connect(ctx, st, nil); err != nil {
		t.Fatal(err)
	}
	cs, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil).Connect(ctx, ct, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cs.Close() })
	return cs, root
}

func lastContent(messages []map[string]any) string {
	s, _ := messages[len(messages)-1]["content"].(string)
	return s
}

// echoTask answers delegate_task calls with the task text.
func echoTask(messages []map[string]any) string {
	task, _, _ := strings.Cut(lastContent(messages), "\n")
	return answer("done: " + task + "\nCONFIDENCE: high - echoed")
}

func callParallel(t *testing.T, cs *mcp.ClientSession, tasks []map[string]any) (*mcp.CallToolResult, ParallelOutput) {
	t.Helper()
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: "run_parallel", Arguments: map[string]any{"tasks": tasks}})
	if err != nil {
		t.Fatal(err)
	}
	var out ParallelOutput
	b, _ := json.Marshal(res.StructuredContent)
	json.Unmarshal(b, &out)
	return res, out
}

func delegateTasks(n int) []map[string]any {
	var tasks []map[string]any
	for i := range n {
		tasks = append(tasks, map[string]any{"tool": "delegate_task", "arguments": map[string]any{"task": fmt.Sprintf("task %d", i+1)}})
	}
	return tasks
}

func TestRunParallelRespectsLimit(t *testing.T) {
	fake := &concurrentVLLM{delay: 100 * time.Millisecond, reply: echoTask}
	cs, _ := parallelSession(t, fake, 2)

	start := time.Now()
	res, out := callParallel(t, cs, delegateTasks(5))
	elapsed := time.Since(start)

	if res.IsError || out.Failed != 0 || len(out.Results) != 5 {
		t.Fatalf("result = %+v", out)
	}
	for i, r := range out.Results {
		if r.Index != i+1 || !strings.Contains(answerOf(r), fmt.Sprintf("done: task %d", i+1)) {
			t.Errorf("result %d out of order or wrong: %+v", i, r)
		}
	}
	if got := fake.max(); got != 2 {
		t.Errorf("max requests in flight = %d, want 2", got)
	}
	// 5 tasks, 2 at a time, 100ms each: three rounds, well under five.
	if elapsed > 450*time.Millisecond {
		t.Errorf("took %v; tasks did not overlap", elapsed)
	}
	text := res.Content[0].(*mcp.TextContent).Text
	if !strings.Contains(text, "## Task 5: delegate_task") || !strings.Contains(text, "[local-agent parallel tasks=5 failed=0") {
		t.Errorf("text = %s", text)
	}
}

// answerOf returns the answer in a task's structured output.
func answerOf(r ParallelResult) string {
	var o struct {
		Answer string `json:"answer"`
	}
	b, _ := json.Marshal(r.Output)
	json.Unmarshal(b, &o)
	return o.Answer
}

// Claude Code reads the structured content in place of the text, so each
// answer must appear there once, not also as a copy of the task's text.
func TestRunParallelAnswerAppearsOnce(t *testing.T) {
	fake := &concurrentVLLM{reply: echoTask}
	cs, _ := parallelSession(t, fake, 2)

	res, out := callParallel(t, cs, []map[string]any{
		{"tool": "delegate_task", "arguments": map[string]any{"task": "alpha"}},
		{"tool": "search_code", "arguments": map[string]any{"query": "beta"}},
		{"tool": "search_code", "arguments": map[string]any{"query": ""}},
	})
	if res.IsError || out.Failed != 1 {
		t.Fatalf("out = %+v", out)
	}
	b, _ := json.Marshal(res.StructuredContent)
	for _, want := range []string{"done: alpha", "done: Find in the code: beta"} {
		if n := strings.Count(string(b), want); n != 1 {
			t.Errorf("%q appears %d times in structured content, want 1:\n%s", want, n, b)
		}
	}
	for _, r := range out.Results[:2] {
		if r.Error != "" || answerOf(r) == "" {
			t.Errorf("task %d: success should carry output only: %+v", r.Index, r)
		}
	}
	if r := out.Results[2]; r.Output != nil || !strings.Contains(r.Error, "query must not be empty") {
		t.Errorf("task 3: failure should carry error only: %+v", r)
	}
	// The text content still shows each task with its footer.
	text := res.Content[0].(*mcp.TextContent).Text
	if strings.Count(text, "[local-agent confidence=") != 2 || !strings.Contains(text, "## Task 3: search_code (failed)") {
		t.Errorf("text = %s", text)
	}
}

func TestConcurrentToolCallsOverlap(t *testing.T) {
	fake := &concurrentVLLM{delay: 100 * time.Millisecond, reply: echoTask}
	cs, _ := parallelSession(t, fake, 3)

	var wg sync.WaitGroup
	for i := range 3 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: "delegate_task", Arguments: map[string]any{"task": fmt.Sprint(i)}})
			if err != nil || res.IsError {
				t.Errorf("call %d: %v %+v", i, err, res)
			}
		}()
	}
	wg.Wait()
	if got := fake.max(); got != 3 {
		t.Errorf("max requests in flight = %d, want 3 (separate tool calls should run concurrently)", got)
	}
}

func TestRunParallelValidation(t *testing.T) {
	fake := &concurrentVLLM{reply: echoTask}
	cs, _ := parallelSession(t, fake, 2)

	for name, tc := range map[string]struct {
		tasks []map[string]any
		want  string
	}{
		"empty":        {nil, "must not be empty"},
		"too many":     {delegateTasks(17), "at most 16"},
		"unknown tool": {[]map[string]any{{"tool": "rm", "arguments": map[string]any{}}}, `unknown tool "rm"`},
		"duplicate target": {[]map[string]any{
			{"tool": "generate_tests", "arguments": map[string]any{"target": "pkg/a.go"}},
			{"tool": "generate_tests", "arguments": map[string]any{"target": "./pkg/a.go"}},
		}, "both generate tests"},
	} {
		res, _ := callParallel(t, cs, tc.tasks)
		if !res.IsError || !strings.Contains(res.Content[0].(*mcp.TextContent).Text, tc.want) {
			t.Errorf("%s: got %v %s, want error containing %q", name, res.IsError, res.Content[0].(*mcp.TextContent).Text, tc.want)
		}
	}

	// A bad task fails alone; the others still run.
	res, out := callParallel(t, cs, []map[string]any{
		{"tool": "delegate_task", "arguments": map[string]any{"task": "ok"}},
		{"tool": "delegate_task", "arguments": map[string]any{"tsk": "typo"}},
		{"tool": "search_code", "arguments": map[string]any{"query": ""}},
	})
	if res.IsError || out.Failed != 2 || out.Results[0].IsError || !out.Results[1].IsError || !out.Results[2].IsError {
		t.Fatalf("out = %+v", out)
	}
	if !strings.Contains(out.Results[1].Error, `unknown field "tsk"`) {
		t.Errorf("typo error = %q", out.Results[1].Error)
	}
}

var targetRE = regexp.MustCompile(`Write unit tests for (\S+)\.go`)

// writeTests makes each generate_tests agent write <target>_test.go, then
// answer.
func writeTests(messages []map[string]any) string {
	if len(messages) > 2 {
		return answer("wrote tests\nCONFIDENCE: high - ok")
	}
	m := targetRE.FindStringSubmatch(messages[1]["content"].(string))
	return toolCall("1", "write_file", fmt.Sprintf(`{"path":%q,"content":"package x\n"}`, m[1]+"_test.go"))
}

func TestRunParallelGenerateTests(t *testing.T) {
	fake := &concurrentVLLM{delay: 50 * time.Millisecond, reply: writeTests}
	cs, root := parallelSession(t, fake, 4)

	// pkg/a.go and pkg/b.go share a directory, so they run one after the
	// other; other/c.go runs alongside.
	res, out := callParallel(t, cs, []map[string]any{
		{"tool": "generate_tests", "arguments": map[string]any{"target": "pkg/a.go"}},
		{"tool": "generate_tests", "arguments": map[string]any{"target": "pkg/b.go"}},
		{"tool": "generate_tests", "arguments": map[string]any{"target": "other/c.go"}},
	})
	if res.IsError || out.Failed != 0 {
		t.Fatalf("out = %+v", out)
	}
	for _, f := range []string{"pkg/a_test.go", "pkg/b_test.go", "other/c_test.go"} {
		if _, err := os.Stat(filepath.Join(root, f)); err != nil {
			t.Error(err)
		}
	}
	if got := fake.max(); got != 2 {
		t.Errorf("max requests in flight = %d, want 2 (pkg/ serialized, other/ alongside)", got)
	}
	b, _ := json.Marshal(out.Results[0].Output)
	var a AgentOutput
	json.Unmarshal(b, &a)
	if len(a.FilesWritten) != 1 || a.FilesWritten[0] != "pkg/a_test.go" {
		t.Errorf("task 1 files_written = %v", a.FilesWritten)
	}
}

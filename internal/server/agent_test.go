package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
)

// scriptedVLLM replays a fixed sequence of assistant messages and records
// every request it receives.
type scriptedVLLM struct {
	mu       sync.Mutex
	replies  []string // raw JSON of choices[0].message
	requests []map[string]any
}

func (s *scriptedVLLM) handler(t *testing.T) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"object":"list","data":[{"id":"fake-model","object":"model","created":0,"owned_by":"vllm"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		json.NewDecoder(r.Body).Decode(&req)
		s.mu.Lock()
		s.requests = append(s.requests, req)
		i := len(s.requests) - 1
		s.mu.Unlock()
		if i >= len(s.replies) {
			t.Errorf("unexpected extra request %d", i)
			i = len(s.replies) - 1
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"id":"c","object":"chat.completion","created":0,"model":"fake-model","choices":[{"index":0,"finish_reason":"stop","message":` +
			s.replies[i] + `}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	})
	return mux
}

func toolCall(id, name, args string) string {
	b, _ := json.Marshal(args)
	return `{"role":"assistant","content":null,"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"` + name + `","arguments":` + string(b) + `}}]}`
}

func answer(text string) string {
	b, _ := json.Marshal(text)
	return `{"role":"assistant","content":` + string(b) + `}`
}

func agentSession(t *testing.T, replies []string, maxSteps int, thinking ...string) (*mcp.ClientSession, *scriptedVLLM, string) {
	t.Helper()
	root := t.TempDir()
	os.MkdirAll(filepath.Join(root, "pkg"), 0o755)
	os.WriteFile(filepath.Join(root, "pkg", "config.go"), []byte("package pkg\n\nfunc ParseConfig() {}\n"), 0o644)

	sv := &scriptedVLLM{replies: replies}
	ts := httptest.NewServer(sv.handler(t))
	t.Cleanup(ts.Close)

	think := map[string]bool{}
	for _, tool := range thinking {
		think[tool] = true
	}
	srv := New(llm.New(llm.Config{BaseURL: ts.URL + "/v1"}), Config{Root: root, AllowedCommands: []string{"echo"}, MaxSteps: maxSteps, ThinkingTools: think})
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
	return cs, sv, root
}

func callAgent(t *testing.T, cs *mcp.ClientSession, name string, args map[string]any) AgentOutput {
	t.Helper()
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		t.Fatal(err)
	}
	if res.IsError {
		t.Fatalf("tool error: %s", res.Content[0].(*mcp.TextContent).Text)
	}
	b, _ := json.Marshal(res.StructuredContent)
	var out AgentOutput
	json.Unmarshal(b, &out)
	return out
}

func TestSearchCodeLoop(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		toolCall("1", "grep", `{"pattern":"ParseConfig"}`),
		toolCall("2", "read_file", `{"path":"pkg/config.go"}`),
		answer("<think>internal</think>\n pkg/config.go:3 - ParseConfig is defined here\nCONFIDENCE: high - confirmed with read_file\n"),
	}, 10)

	out := callAgent(t, cs, "search_code", map[string]any{"query": "where is ParseConfig defined"})

	if out.Answer != "pkg/config.go:3 - ParseConfig is defined here" {
		t.Errorf("answer = %q", out.Answer)
	}
	if out.Confidence != "high" || out.ConfidenceNote != "confirmed with read_file" {
		t.Errorf("confidence = %q / %q", out.Confidence, out.ConfidenceNote)
	}
	if out.Steps != 3 || out.StoppedEarly {
		t.Errorf("steps = %d, stopped early = %v", out.Steps, out.StoppedEarly)
	}
	if len(out.FilesRead) != 1 || out.FilesRead[0] != "pkg/config.go" {
		t.Errorf("files_read = %v", out.FilesRead)
	}
	if out.PromptTokens != 30 || out.CompletionTokens != 15 {
		t.Errorf("tokens = %d/%d", out.PromptTokens, out.CompletionTokens)
	}

	// The grep result must have been sent back to the model as a tool message.
	msgs := sv.requests[1]["messages"].([]any)
	last := msgs[len(msgs)-1].(map[string]any)
	if last["role"] != "tool" || !strings.Contains(last["content"].(string), "pkg/config.go:3:") {
		t.Errorf("tool result not passed back: %v", last)
	}
	// search_code must not offer write tools.
	for _, tool := range sv.requests[0]["tools"].([]any) {
		name := tool.(map[string]any)["function"].(map[string]any)["name"]
		if name == "write_file" || name == "run_command" {
			t.Errorf("search_code offered %v", name)
		}
	}
	// Thinking is off by default.
	kw := sv.requests[0]["chat_template_kwargs"].(map[string]any)
	if kw["enable_thinking"] != false {
		t.Errorf("chat_template_kwargs = %v", kw)
	}
}

func TestStepLimitForcesAnswer(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		toolCall("1", "list_dir", `{}`),
		toolCall("2", "list_dir", `{"path":"pkg"}`),
		answer("partial answer\nCONFIDENCE: high - looks fine"),
	}, 2)

	out := callAgent(t, cs, "summarize", map[string]any{"paths": []string{"pkg"}})
	if !out.StoppedEarly || out.Answer != "partial answer" || out.Steps != 3 {
		t.Errorf("out = %+v", out)
	}
	if out.Confidence != "low" {
		t.Errorf("confidence = %q, want low when stopped early", out.Confidence)
	}
	if _, ok := sv.requests[2]["tools"]; ok {
		t.Error("final forced-answer request should offer no tools")
	}
}

func TestToolErrorsGoBackToModel(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		toolCall("1", "no_such_tool", `{}`),
		toolCall("2", "read_file", `{"path":"../../etc/passwd"}`),
		toolCall("3", "run_command", `{"command":"rm -rf /"}`),
		answer("done\nCONFIDENCE: low - nothing worked"),
	}, 10)

	out := callAgent(t, cs, "generate_tests", map[string]any{"target": "pkg/config.go"})
	if out.Answer != "done" {
		t.Errorf("answer = %q", out.Answer)
	}
	wantErr := []string{"unknown tool", "no such file", "command not allowed"}
	for i, want := range wantErr {
		msgs := sv.requests[i+1]["messages"].([]any)
		content := msgs[len(msgs)-1].(map[string]any)["content"].(string)
		if !strings.HasPrefix(content, "error:") || !strings.Contains(content, want) {
			t.Errorf("request %d tool result = %q, want error containing %q", i+1, content, want)
		}
	}
	if len(out.CommandsRun) != 0 {
		t.Errorf("rejected command recorded as run: %v", out.CommandsRun)
	}
}

func TestGenerateTestsWritesAndRuns(t *testing.T) {
	cs, _, root := agentSession(t, []string{
		toolCall("1", "write_file", `{"path":"pkg/config_test.go","content":"package pkg\n"}`),
		toolCall("2", "run_command", `{"command":"echo ok"}`),
		answer("wrote pkg/config_test.go; tests pass\nCONFIDENCE: high - ran them"),
	}, 10)

	out := callAgent(t, cs, "generate_tests", map[string]any{"target": "pkg/config.go", "test_command": "echo ok"})
	if len(out.FilesWritten) != 1 || out.FilesWritten[0] != "pkg/config_test.go" {
		t.Errorf("files_written = %v", out.FilesWritten)
	}
	if len(out.CommandsRun) != 1 || out.CommandsRun[0] != "echo ok" {
		t.Errorf("commands_run = %v", out.CommandsRun)
	}
	if _, err := os.Stat(filepath.Join(root, "pkg", "config_test.go")); err != nil {
		t.Error(err)
	}
}

func TestMissingConfidenceIsRequested(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		answer("pkg/config.go:3 - ParseConfig"),
		answer("CONFIDENCE: medium - only grepped"),
	}, 10)

	out := callAgent(t, cs, "search_code", map[string]any{"query": "ParseConfig"})
	if out.Answer != "pkg/config.go:3 - ParseConfig" || out.Confidence != "medium" || out.Steps != 2 {
		t.Errorf("out = %+v", out)
	}
	if _, ok := sv.requests[1]["tools"]; ok {
		t.Error("follow-up request should offer no tools")
	}
	task := sv.requests[0]["messages"].([]any)[1].(map[string]any)["content"].(string)
	if !strings.Contains(task, "Remember: your final reply must end with the line") {
		t.Errorf("task lacks confidence reminder: %q", task)
	}
}

func TestDelegateMissingConfidenceIsRequested(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		answer("fix(client): add timeout"),
		answer("CONFIDENCE: high - simple diff"),
	}, 10)
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "delegate_task", Arguments: map[string]any{"task": "commit message", "context": "diff"},
	})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(res.StructuredContent)
	var out DelegateOutput
	json.Unmarshal(b, &out)
	if out.Answer != "fix(client): add timeout" || out.Confidence != "high" || len(sv.requests) != 2 {
		t.Errorf("out = %+v, requests = %d", out, len(sv.requests))
	}
}

func TestThinkingPerTool(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		answer("summary\nCONFIDENCE: high - read it"),
		answer("pkg/config.go:3\nCONFIDENCE: high - grepped"),
	}, 10, "summarize")

	callAgent(t, cs, "summarize", map[string]any{"paths": []string{"pkg"}})
	callAgent(t, cs, "search_code", map[string]any{"query": "ParseConfig"})

	for i, want := range []bool{true, false} {
		kw := sv.requests[i]["chat_template_kwargs"].(map[string]any)
		if kw["enable_thinking"] != want {
			t.Errorf("request %d enable_thinking = %v, want %v", i, kw["enable_thinking"], want)
		}
	}
}

func TestThinkArgumentOverridesDefault(t *testing.T) {
	cs, sv, _ := agentSession(t, []string{
		answer("summary\nCONFIDENCE: high - read it"),
		answer("pkg/config.go:3\nCONFIDENCE: high - grepped"),
		answer("text\nCONFIDENCE: high - easy"),
		answer("text\nCONFIDENCE: high - easy"),
	}, 10, "summarize")

	off := callAgent(t, cs, "summarize", map[string]any{"paths": []string{"pkg"}, "think": false})
	on := callAgent(t, cs, "search_code", map[string]any{"query": "ParseConfig", "think": true})
	if off.Thinking || !on.Thinking {
		t.Errorf("thinking reported: summarize=%v search_code=%v", off.Thinking, on.Thinking)
	}
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "delegate_task", Arguments: map[string]any{"task": "x", "think": true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if text := res.Content[0].(*mcp.TextContent).Text; !strings.HasSuffix(text, "thinking=true]") {
		t.Errorf("delegate footer = %q", text)
	}
	// run_parallel passes think through to each task.
	if _, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "run_parallel", Arguments: map[string]any{"tasks": []any{
			map[string]any{"tool": "delegate_task", "arguments": map[string]any{"task": "y", "think": true}},
		}},
	}); err != nil {
		t.Fatal(err)
	}

	for i, want := range []bool{false, true, true, true} {
		kw := sv.requests[i]["chat_template_kwargs"].(map[string]any)
		if kw["enable_thinking"] != want {
			t.Errorf("request %d enable_thinking = %v, want %v", i, kw["enable_thinking"], want)
		}
	}
}

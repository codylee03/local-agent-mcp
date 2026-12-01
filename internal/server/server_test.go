package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
)

// fakeVLLM mimics the parts of vLLM's OpenAI-compatible API that we use.
func fakeVLLM(t *testing.T, gotPrompt *string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"object":"list","data":[{"id":"fake-model","object":"model","created":0,"owned_by":"vllm"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		if req.Model != "fake-model" {
			t.Errorf("model = %q, want fake-model (auto-detected)", req.Model)
		}
		*gotPrompt = req.Messages[len(req.Messages)-1].Content
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"id":"c1","object":"chat.completion","created":0,"model":"fake-model",
			"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"\n\nSUMMARY\nCONFIDENCE: medium - ok\n"}}],
			"usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15}}`))
	})
	return httptest.NewServer(mux)
}

func connect(t *testing.T, baseURL string) *mcp.ClientSession {
	t.Helper()
	ctx := context.Background()
	srv := New(llm.New(llm.Config{BaseURL: baseURL}), Config{Root: t.TempDir()})
	st, ct := mcp.NewInMemoryTransports()
	if _, err := srv.Connect(ctx, st, nil); err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	cs, err := client.Connect(ctx, ct, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cs.Close() })
	return cs
}

func TestDelegateTask(t *testing.T) {
	var prompt string
	vllm := fakeVLLM(t, &prompt)
	defer vllm.Close()
	cs := connect(t, vllm.URL+"/v1")

	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name:      "delegate_task",
		Arguments: map[string]any{"task": "Summarize this", "context": "some long text"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.IsError {
		t.Fatalf("tool error: %v", res.Content[0].(*mcp.TextContent).Text)
	}
	if got := res.Content[0].(*mcp.TextContent).Text; got != "SUMMARY\n\n[local-agent confidence=medium thinking=false]" {
		t.Errorf("text = %q", got)
	}
	if !strings.Contains(prompt, "Summarize this") || !strings.Contains(prompt, "<context>\nsome long text\n</context>") {
		t.Errorf("prompt not built as expected: %q", prompt)
	}
	b, _ := json.Marshal(res.StructuredContent)
	var out DelegateOutput
	json.Unmarshal(b, &out)
	if out.PromptTokens != 12 || out.CompletionTokens != 3 || out.Model != "fake-model" {
		t.Errorf("structured output = %+v", out)
	}
}

func TestDelegateTaskEmpty(t *testing.T) {
	var prompt string
	vllm := fakeVLLM(t, &prompt)
	defer vllm.Close()
	cs := connect(t, vllm.URL+"/v1")

	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "delegate_task", Arguments: map[string]any{"task": "  "},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !res.IsError {
		t.Error("expected IsError for empty task")
	}
}

func TestDelegateTaskServerDown(t *testing.T) {
	cs := connect(t, "http://127.0.0.1:1/v1")
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "delegate_task", Arguments: map[string]any{"task": "hi"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !res.IsError || !strings.Contains(res.Content[0].(*mcp.TextContent).Text, "local LLM call failed") {
		t.Errorf("expected a clear failure, got %+v", res.Content)
	}
}

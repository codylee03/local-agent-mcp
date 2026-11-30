// Package server defines the MCP tools exposed to Claude Code.
package server

import (
	"context"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
)

// Version is reported to MCP clients.
const Version = "0.1.0"

const delegateDescription = `Delegate a simple, self-contained task to a local LLM running on vLLM, to save Claude tokens.

Good fits: summarizing text you pass in, rewriting or reformatting, drafting boilerplate, answering a narrow question about a snippet you include.
Poor fits: tasks that need repository-wide reasoning, careful judgment, or exact correctness without review.

The local model cannot see files or the conversation: put everything it needs in "task" and "context". Review its answer before relying on it.`

const systemPrompt = `You are a focused assistant handling a subtask delegated by another AI agent.
Do exactly what the task asks, using only the provided context.
Be concise. Do not add preamble or closing remarks.
If the context is insufficient to complete the task, say so plainly instead of guessing.`

// DelegateInput is the input of the delegate_task tool.
type DelegateInput struct {
	Task    string `json:"task" jsonschema:"What the local model should do, stated precisely"`
	Context string `json:"context,omitempty" jsonschema:"Text, code or data the task needs; the local model sees nothing else"`
}

// DelegateOutput is the structured result of the delegate_task tool.
type DelegateOutput struct {
	Answer           string `json:"answer"`
	Model            string `json:"model"`
	PromptTokens     int64  `json:"prompt_tokens"`
	CompletionTokens int64  `json:"completion_tokens"`
	DurationMs       int64  `json:"duration_ms"`
}

// New builds the MCP server around a vLLM client.
func New(client *llm.Client) *mcp.Server {
	s := mcp.NewServer(&mcp.Implementation{Name: "local-agent", Version: Version}, nil)

	mcp.AddTool(s, &mcp.Tool{Name: "delegate_task", Description: delegateDescription},
		func(ctx context.Context, _ *mcp.CallToolRequest, in DelegateInput) (*mcp.CallToolResult, DelegateOutput, error) {
			if strings.TrimSpace(in.Task) == "" {
				return errorResult("task must not be empty"), DelegateOutput{}, nil
			}
			user := in.Task
			if in.Context != "" {
				user += "\n\n<context>\n" + in.Context + "\n</context>"
			}
			res, err := client.Complete(ctx, systemPrompt, user)
			if err != nil {
				return errorResult("local LLM call failed: " + err.Error()), DelegateOutput{}, nil
			}
			out := DelegateOutput{
				Answer:           res.Content,
				Model:            res.Model,
				PromptTokens:     res.PromptTokens,
				CompletionTokens: res.CompletionTokens,
				DurationMs:       res.Duration.Milliseconds(),
			}
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: res.Content}}}, out, nil
		})

	return s
}

func errorResult(msg string) *mcp.CallToolResult {
	return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: msg}}}
}

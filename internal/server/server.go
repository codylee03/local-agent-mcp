// Package server defines the MCP tools exposed to Claude Code.
package server

import (
	"context"
	"fmt"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/agent"
	"github.com/codylee03/local-agent-mcp/internal/llm"
	"github.com/codylee03/local-agent-mcp/internal/workspace"
)

// Version is reported to MCP clients.
const Version = "0.2.0"

// Config controls the agent tools.
type Config struct {
	Root            string   // project directory the agent may access
	AllowedCommands []string // command prefixes run_command accepts
	MaxSteps        int      // model calls per agent run
}

// New builds the MCP server around a vLLM client.
func New(client *llm.Client, cfg Config) *mcp.Server {
	s := mcp.NewServer(&mcp.Implementation{Name: "local-agent", Version: Version}, nil)
	h := &handlers{llm: client, cfg: cfg, agent: &agent.Agent{LLM: client, MaxSteps: cfg.MaxSteps}}

	mcp.AddTool(s, &mcp.Tool{Name: "delegate_task", Description: delegateDescription}, h.delegate)
	mcp.AddTool(s, &mcp.Tool{Name: "summarize", Description: summarizeDescription}, h.summarize)
	mcp.AddTool(s, &mcp.Tool{Name: "search_code", Description: searchDescription}, h.searchCode)
	mcp.AddTool(s, &mcp.Tool{Name: "generate_tests", Description: testsDescription}, h.generateTests)
	return s
}

type handlers struct {
	llm   *llm.Client
	cfg   Config
	agent *agent.Agent
}

// ---- delegate_task: single call, no tools ----

const delegateDescription = `Delegate a simple, self-contained task to a local LLM running on vLLM, to save Claude tokens.

Good fits: summarizing text you pass in, rewriting or reformatting, drafting boilerplate, answering a narrow question about a snippet you include.
Poor fits: tasks that need repository-wide reasoning, careful judgment, or exact correctness without review.

The local model cannot see files or the conversation: put everything it needs in "task" and "context". Review its answer before relying on it.`

const delegateSystem = `You are a focused assistant handling a subtask delegated by another AI agent.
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

func (h *handlers) delegate(ctx context.Context, _ *mcp.CallToolRequest, in DelegateInput) (*mcp.CallToolResult, DelegateOutput, error) {
	if strings.TrimSpace(in.Task) == "" {
		return errorResult("task must not be empty"), DelegateOutput{}, nil
	}
	user := in.Task
	if in.Context != "" {
		user += "\n\n<context>\n" + in.Context + "\n</context>"
	}
	res, err := h.llm.Complete(ctx, delegateSystem, user)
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
	return textResult(res.Content), out, nil
}

// ---- agent tools ----

// AgentOutput is the structured result of every agent-backed tool.
type AgentOutput struct {
	Answer           string   `json:"answer"`
	Model            string   `json:"model"`
	Steps            int      `json:"steps" jsonschema:"Model calls made"`
	StoppedEarly     bool     `json:"stopped_early" jsonschema:"True if the step limit cut the run short; treat the answer as partial"`
	FilesRead        []string `json:"files_read"`
	FilesWritten     []string `json:"files_written"`
	CommandsRun      []string `json:"commands_run"`
	PromptTokens     int64    `json:"prompt_tokens"`
	CompletionTokens int64    `json:"completion_tokens"`
	DurationMs       int64    `json:"duration_ms"`
}

const agentSystemBase = `You are a coding assistant running locally, handling a subtask delegated by another AI agent (Claude).
You work inside one project directory and can only see it through your tools. Paths are relative to the project root.
Use tools to gather facts; never invent file contents, names or line numbers.
Keep tool calls purposeful: list or grep first to find what matters, then read only the relevant parts.
When done, reply with the final answer only, no preamble. If you could not complete the task, say what is missing.`

// run executes the agent with a fresh workspace so concurrent calls do not
// share their activity records.
func (h *handlers) run(ctx context.Context, system, task string, write bool) (*mcp.CallToolResult, AgentOutput, error) {
	ws, err := workspace.New(h.cfg.Root, h.cfg.AllowedCommands)
	if err != nil {
		return errorResult("workspace: " + err.Error()), AgentOutput{}, nil
	}
	tools := agent.ReadTools(ws)
	if write {
		tools = append(tools, agent.WriteTools(ws)...)
	}
	res, err := h.agent.Run(ctx, agentSystemBase+"\n\n"+system, task, tools)
	if err != nil {
		return errorResult("local agent failed: " + err.Error()), AgentOutput{}, nil
	}
	read, written, cmds := ws.Activity()
	out := AgentOutput{
		Answer:           res.Answer,
		Model:            res.Model,
		Steps:            res.Steps,
		StoppedEarly:     res.StoppedEarly,
		FilesRead:        nonNil(read),
		FilesWritten:     nonNil(written),
		CommandsRun:      nonNil(cmds),
		PromptTokens:     res.PromptTokens,
		CompletionTokens: res.CompletionTokens,
		DurationMs:       res.Duration.Milliseconds(),
	}
	return textResult(res.Answer), out, nil
}

// summarize

const summarizeDescription = `Have a local LLM agent read files in this project and summarize them, to save Claude tokens on bulk reading.

The agent can list, grep and read files itself, so pass paths rather than file contents. Good fits: "what does this package do", summarizing long files, logs or docs.
Returns the summary plus the files it actually read. Spot-check important claims before relying on them.`

// SummarizeInput is the input of the summarize tool.
type SummarizeInput struct {
	Paths []string `json:"paths,omitempty" jsonschema:"Files or directories to summarize, relative to the project root"`
	Text  string   `json:"text,omitempty" jsonschema:"Text to summarize directly, instead of or in addition to paths"`
	Focus string   `json:"focus,omitempty" jsonschema:"What the summary should concentrate on, e.g. 'public API' or 'error handling'"`
}

func (h *handlers) summarize(ctx context.Context, _ *mcp.CallToolRequest, in SummarizeInput) (*mcp.CallToolResult, AgentOutput, error) {
	if len(in.Paths) == 0 && strings.TrimSpace(in.Text) == "" {
		return errorResult("give paths or text to summarize"), AgentOutput{}, nil
	}
	var task strings.Builder
	task.WriteString("Summarize the following.\n")
	if len(in.Paths) > 0 {
		fmt.Fprintf(&task, "Paths (read them; for directories, list them and read the important files): %s\n", strings.Join(in.Paths, ", "))
	}
	if in.Focus != "" {
		fmt.Fprintf(&task, "Focus on: %s\n", in.Focus)
	}
	if in.Text != "" {
		fmt.Fprintf(&task, "\n<text>\n%s\n</text>\n", in.Text)
	}
	return h.run(ctx, "Write a concise, structured summary (short paragraphs or bullets). Name files and key identifiers exactly as they appear.", task.String(), false)
}

// search_code

const searchDescription = `Have a local LLM agent search this project's code and report where something is defined, used or handled, to save Claude tokens on exploratory searching.

Ask in plain words, e.g. "where are HTTP retries configured" or "all callers of ParseConfig". Returns file:line locations with one-line explanations, plus the files it read. Verify locations before editing them.`

// SearchInput is the input of the search_code tool.
type SearchInput struct {
	Query string `json:"query" jsonschema:"What to find, in plain words"`
	Path  string `json:"path,omitempty" jsonschema:"Limit the search to this directory, relative to the project root"`
}

func (h *handlers) searchCode(ctx context.Context, _ *mcp.CallToolRequest, in SearchInput) (*mcp.CallToolResult, AgentOutput, error) {
	if strings.TrimSpace(in.Query) == "" {
		return errorResult("query must not be empty"), AgentOutput{}, nil
	}
	task := "Find in the code: " + in.Query
	if in.Path != "" {
		task += "\nSearch only under: " + in.Path
	}
	return h.run(ctx, `Answer as a list of locations, one per line, in the form "path:line - what is there".
Only list locations you confirmed with grep or read_file. End with one sentence summarizing the answer.`, task, false)
}

// generate_tests

const testsDescription = `Have a local LLM agent write unit tests for a file in this project, run them, and fix them until they pass, to save Claude tokens on routine test writing.

The agent follows the project's existing test conventions, writes test files, and can run only allow-listed test commands. Review the written files (listed in files_written) before keeping them.`

// TestsInput is the input of the generate_tests tool.
type TestsInput struct {
	Target       string `json:"target" jsonschema:"Source file to test, relative to the project root"`
	Instructions string `json:"instructions,omitempty" jsonschema:"Extra guidance, e.g. which functions or edge cases to cover"`
	TestCommand  string `json:"test_command,omitempty" jsonschema:"Command that runs the tests, e.g. 'go test ./pkg/foo'; the agent picks one if empty"`
}

func (h *handlers) generateTests(ctx context.Context, _ *mcp.CallToolRequest, in TestsInput) (*mcp.CallToolResult, AgentOutput, error) {
	if strings.TrimSpace(in.Target) == "" {
		return errorResult("target must not be empty"), AgentOutput{}, nil
	}
	var task strings.Builder
	fmt.Fprintf(&task, "Write unit tests for %s.\n", in.Target)
	if in.Instructions != "" {
		fmt.Fprintf(&task, "Guidance: %s\n", in.Instructions)
	}
	if in.TestCommand != "" {
		fmt.Fprintf(&task, "Run the tests with: %s\n", in.TestCommand)
	}
	return h.run(ctx, `Steps: read the target file; look for existing tests nearby and follow their style, package and framework; write the test file with write_file; run the tests with run_command; if they fail, fix the tests (not the source file) and run again.
Do not modify non-test files.
Final answer: the test file path(s), what the tests cover, and the last test run result.`, task.String(), true)
}

// ---- helpers ----

func textResult(s string) *mcp.CallToolResult {
	return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: s}}}
}

func errorResult(msg string) *mcp.CallToolResult {
	return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: msg}}}
}

func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// Package server defines the MCP tools exposed to Claude Code.
package server

import (
	"context"
	"fmt"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/openai/openai-go"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/agent"
	"github.com/codylee03/local-agent-mcp/internal/llm"
	"github.com/codylee03/local-agent-mcp/internal/workspace"
)

// Version is reported to MCP clients.
const Version = "0.4.0"

// Config controls the agent tools.
type Config struct {
	Root            string   // project directory the agent may access
	AllowedCommands []string // command prefixes run_command accepts
	MaxSteps        int      // model calls per agent run
	MaxParallel     int      // tool calls running the local model at once; default 4
	// ThinkingTools lists the tools whose model calls enable the chat
	// template's thinking mode. Others run with it off.
	ThinkingTools map[string]bool
}

// ToolNames lists every tool this server exposes.
var ToolNames = []string{"delegate_task", "summarize", "search_code", "generate_tests"}

// New builds the MCP server around a vLLM client.
func New(client *llm.Client, cfg Config) *mcp.Server {
	s := mcp.NewServer(&mcp.Implementation{Name: "local-agent", Version: Version}, &mcp.ServerOptions{Instructions: Instructions})
	h := &handlers{llm: client, cfg: cfg}

	// Read-only tools are marked so clients may run several of them at once.
	mcp.AddTool(s, &mcp.Tool{Name: "delegate_task", Description: delegateDescription, Annotations: readOnly}, h.delegate)
	mcp.AddTool(s, &mcp.Tool{Name: "summarize", Description: summarizeDescription, Annotations: readOnly}, h.summarize)
	mcp.AddTool(s, &mcp.Tool{Name: "search_code", Description: searchDescription, Annotations: readOnly}, h.searchCode)
	mcp.AddTool(s, &mcp.Tool{Name: "generate_tests", Description: testsDescription}, h.generateTests)
	addParallel(s, h)
	return s
}

// Instructions are sent to the MCP client at initialization. Claude Code adds
// them to the model's context, so they carry the delegation policy.
const Instructions = `local-agent runs a smaller LLM on the user's own GPU. Calls cost the user nothing in Claude tokens, but the model is weaker than you and its output must be checked.

Delegate when the work is mostly reading or routine writing and the result is cheap for you to verify:
- reading many files or long files just to learn what they contain -> summarize
- finding where something is defined, used or configured when you do not already know where to look -> search_code
- writing routine unit tests for one file -> generate_tests
- rewriting, reformatting or drafting text you already have in hand -> delegate_task
- several independent delegations at once (e.g. summarize five packages, tests for three files) -> run_parallel, which runs them concurrently on the local GPU in one call

Do it yourself when:
- the task needs design decisions, subtle reasoning, security judgment, or changes across many files
- you already know the answer or the exact file and line, or a single grep or read would do
- the user asked you specifically to do it, or the result goes straight to the user without review

After every call, check the result before using it. Each result ends with a line like
[local-agent confidence=medium steps=5 stopped_early=false files_read=2 files_written=0 thinking=false]
- confidence=low or stopped_early=true: treat the answer as a lead only; verify it yourself or redo the task.
- search_code: open the reported locations before editing them.
- summarize: confirm any claim you will act on.
- generate_tests: read every file in files_written and run the tests yourself before keeping them.

Thinking: every tool (and every run_parallel task) takes an optional "think" argument. true makes the local model reason before answering: more thorough, 2-5x slower. Omit it to use the server default (normally on for summarize, off for the rest).
- Set think=true when: an earlier result for the same question came back low confidence, stopped early or wrong; a summary must cover a whole package's public API; a search question is conceptual ("how does X decide Y") rather than a lookup.
- Set think=false or omit it for: simple lookups, routine test writing, text conversions. In evaluation thinking made these much slower without making them more accurate.
- Retrying a weak result with think=true is usually cheaper than redoing the work yourself.`

type handlers struct {
	llm *llm.Client
	cfg Config

	// Set by addParallel; see parallel.go.
	slots    chan struct{}         // one per tool call allowed to use the model at once
	claims   *workspace.FileClaims // files written by running agents
	dirLocks *keyedLocks           // generate_tests runs per target directory
}

// clientFor returns the vLLM client for one call. think, when set by the
// caller, overrides the tool's configured default. It also reports whether
// thinking ended up on.
func (h *handlers) clientFor(tool string, think *bool) (*llm.Client, bool) {
	on := h.cfg.ThinkingTools[tool]
	if think != nil {
		on = *think
	}
	return h.llm.WithThinking(on), on
}

// ---- delegate_task: single call, no tools ----

const delegateDescription = `Hand a self-contained text task to the local LLM (single call, no file access). Free in Claude tokens; weaker model, so review the result.

Use for: rewriting, reformatting, translating or summarizing text you already have; drafting boilerplate such as docstrings, commit messages or simple config.
Do not use for: anything needing project files (use summarize or search_code), judgment calls, or answers that must be exactly right without review.

The model sees only "task" and "context", not the conversation or files: include everything it needs.`

const delegateSystem = `You are a focused assistant handling a subtask delegated by another AI agent.
Do exactly what the task asks, using only the provided context.
Be concise. Do not add preamble or closing remarks.
If the context is insufficient to complete the task, say so plainly instead of guessing.

` + confidenceInstruction

// DelegateInput is the input of the delegate_task tool.
type DelegateInput struct {
	Task    string `json:"task" jsonschema:"What the local model should do, stated precisely"`
	Context string `json:"context,omitempty" jsonschema:"Text, code or data the task needs; the local model sees nothing else"`
	Think   *bool  `json:"think,omitempty" jsonschema:"Let the local model reason before answering: more thorough but 2-5x slower. Omit to use the server default for this tool"`
}

// DelegateOutput is the structured result of the delegate_task tool.
type DelegateOutput struct {
	Answer           string `json:"answer"`
	Confidence       string `json:"confidence" jsonschema:"Model's self-assessment: high, medium, low or unknown"`
	ConfidenceNote   string `json:"confidence_note,omitempty"`
	Model            string `json:"model"`
	PromptTokens     int64  `json:"prompt_tokens"`
	CompletionTokens int64  `json:"completion_tokens"`
	DurationMs       int64  `json:"duration_ms"`
	Thinking         bool   `json:"thinking" jsonschema:"Whether thinking mode was on for this call"`
}

func (h *handlers) delegate(ctx context.Context, _ *mcp.CallToolRequest, in DelegateInput) (*mcp.CallToolResult, DelegateOutput, error) {
	if strings.TrimSpace(in.Task) == "" {
		return errorResult("task must not be empty"), DelegateOutput{}, nil
	}
	release, err := h.acquireSlot(ctx)
	if err != nil {
		return errorResult(err.Error()), DelegateOutput{}, nil
	}
	defer release()
	user := in.Task
	if in.Context != "" {
		user += "\n\n<context>\n" + in.Context + "\n</context>"
	}
	user += confidenceReminder
	client, thinking := h.clientFor("delegate_task", in.Think)
	res, err := client.Complete(ctx, delegateSystem, user)
	if err != nil {
		return errorResult("local LLM call failed: " + err.Error()), DelegateOutput{}, nil
	}
	if missingConfidence(res.Content) {
		// Same recovery as the agent tools: ask once for just the rating.
		start := time.Now()
		resp, err := client.Chat(ctx, []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(delegateSystem),
			openai.UserMessage(user),
			openai.AssistantMessage(res.Content),
			openai.UserMessage(confidenceFollowUp),
		}, nil)
		if err == nil {
			res.Content += "\n" + llm.CleanAnswer(resp.Choices[0].Message.Content)
			res.PromptTokens += resp.Usage.PromptTokens
			res.CompletionTokens += resp.Usage.CompletionTokens
			res.Duration += time.Since(start)
		}
	}
	answer, conf, note := parseConfidence(res.Content)
	out := DelegateOutput{
		Answer:           answer,
		Confidence:       conf,
		ConfidenceNote:   note,
		Model:            res.Model,
		PromptTokens:     res.PromptTokens,
		CompletionTokens: res.CompletionTokens,
		DurationMs:       res.Duration.Milliseconds(),
	}
	out.Thinking = thinking
	return textResult(answer + "\n\n" + fmt.Sprintf("[local-agent confidence=%s thinking=%t]", conf, thinking)), out, nil
}

// ---- agent tools ----

// AgentOutput is the structured result of every agent-backed tool.
type AgentOutput struct {
	Answer           string   `json:"answer"`
	Confidence       string   `json:"confidence" jsonschema:"Model's self-assessment (high, medium, low or unknown), capped at low when stopped_early"`
	ConfidenceNote   string   `json:"confidence_note,omitempty"`
	Model            string   `json:"model"`
	Steps            int      `json:"steps" jsonschema:"Model calls made"`
	StoppedEarly     bool     `json:"stopped_early" jsonschema:"True if the step limit cut the run short; treat the answer as partial"`
	FilesRead        []string `json:"files_read"`
	FilesWritten     []string `json:"files_written"`
	CommandsRun      []string `json:"commands_run"`
	PromptTokens     int64    `json:"prompt_tokens"`
	CompletionTokens int64    `json:"completion_tokens"`
	DurationMs       int64    `json:"duration_ms"`
	Thinking         bool     `json:"thinking" jsonschema:"Whether thinking mode was on for this call"`
}

const agentSystemBase = `You are a coding assistant running locally, handling a subtask delegated by another AI agent (Claude).
You work inside one project directory and can only see it through your tools. Paths are relative to the project root.
Use tools to gather facts; never invent file contents, names or line numbers.
Keep tool calls purposeful: list or grep first to find what matters, then read only the relevant parts.
When done, reply with the final answer only, no preamble. If you could not complete the task, say what is missing.

` + confidenceInstruction

// run executes the agent with a fresh workspace so concurrent calls do not
// share their activity records.
func (h *handlers) run(ctx context.Context, tool string, think *bool, system, task string, write bool) (*mcp.CallToolResult, AgentOutput, error) {
	release, err := h.acquireSlot(ctx)
	if err != nil {
		return errorResult(err.Error()), AgentOutput{}, nil
	}
	defer release()
	ws, err := workspace.New(h.cfg.Root, h.cfg.AllowedCommands)
	if err != nil {
		return errorResult("workspace: " + err.Error()), AgentOutput{}, nil
	}
	ws.Claims = h.claims
	defer ws.Close()
	tools := agent.ReadTools(ws)
	if write {
		tools = append(tools, agent.WriteTools(ws)...)
	}
	client, thinking := h.clientFor(tool, think)
	a := &agent.Agent{LLM: client, MaxSteps: h.cfg.MaxSteps, FollowUp: func(answer string) string {
		if missingConfidence(answer) {
			return confidenceFollowUp
		}
		return ""
	}}
	res, err := a.Run(ctx, agentSystemBase+"\n\n"+system, task+confidenceReminder, tools)
	if err != nil {
		return errorResult("local agent failed: " + err.Error()), AgentOutput{}, nil
	}
	read, written, cmds := ws.Activity()
	answer, conf, note := parseConfidence(res.Answer)
	if res.StoppedEarly {
		conf = "low"
		note = strings.TrimSpace("step limit reached before the agent finished. " + note)
	}
	out := AgentOutput{
		Answer:           answer,
		Confidence:       conf,
		ConfidenceNote:   note,
		Model:            res.Model,
		Steps:            res.Steps,
		StoppedEarly:     res.StoppedEarly,
		FilesRead:        nonNil(read),
		FilesWritten:     nonNil(written),
		CommandsRun:      nonNil(cmds),
		PromptTokens:     res.PromptTokens,
		CompletionTokens: res.CompletionTokens,
		DurationMs:       res.Duration.Milliseconds(),
		Thinking:         thinking,
	}
	footer := fmt.Sprintf("[local-agent confidence=%s steps=%d stopped_early=%t files_read=%d files_written=%d thinking=%t]",
		conf, res.Steps, res.StoppedEarly, len(read), len(written), thinking)
	if note != "" {
		footer += "\nconfidence note: " + note
	}
	return textResult(answer + "\n\n" + footer), out, nil
}

// summarize

const summarizeDescription = `Have the local LLM agent read files and summarize them, so you do not spend Claude tokens reading them yourself.

Use for: getting oriented in an unfamiliar package or directory, digesting long files, logs or docs, "what does X do" questions.
Do not use for: a file you are about to edit line by line (read it yourself), or when you need exact details rather than an overview.

Pass paths, not contents; the agent lists and reads files itself. Returns the summary, the files it read and a confidence level.`

// SummarizeInput is the input of the summarize tool.
type SummarizeInput struct {
	Paths []string `json:"paths,omitempty" jsonschema:"Files or directories to summarize, relative to the project root"`
	Text  string   `json:"text,omitempty" jsonschema:"Text to summarize directly, instead of or in addition to paths"`
	Focus string   `json:"focus,omitempty" jsonschema:"What the summary should concentrate on, e.g. 'public API' or 'error handling'"`
	Think *bool    `json:"think,omitempty" jsonschema:"Let the local model reason before answering: more thorough but 2-5x slower. Omit to use the server default for this tool"`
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
	return h.run(ctx, "summarize", in.Think, "Write a concise, structured summary (short paragraphs or bullets). Start with the main exported types and functions a user of this code would call first, then details. Name files and key identifiers exactly as they appear. Before rating your confidence, check that you covered every file you were asked about.", task.String(), false)
}

// search_code

const searchDescription = `Have the local LLM agent search the code and report file:line locations, so you do not spend Claude tokens on exploratory grep-and-read loops.

Use for: "where is X configured", "what calls Y", "which files handle Z", when you do not already know where to look and it may take several searches.
Do not use for: a single known symbol that one grep finds, or when you already know the file.

Ask in plain words. Returns locations with one-line explanations and a confidence level. Open a location before editing it.`

// SearchInput is the input of the search_code tool.
type SearchInput struct {
	Query string `json:"query" jsonschema:"What to find, in plain words"`
	Path  string `json:"path,omitempty" jsonschema:"Limit the search to this directory, relative to the project root"`
	Think *bool  `json:"think,omitempty" jsonschema:"Let the local model reason before answering: more thorough but 2-5x slower. Omit to use the server default for this tool"`
}

func (h *handlers) searchCode(ctx context.Context, _ *mcp.CallToolRequest, in SearchInput) (*mcp.CallToolResult, AgentOutput, error) {
	if strings.TrimSpace(in.Query) == "" {
		return errorResult("query must not be empty"), AgentOutput{}, nil
	}
	task := "Find in the code: " + in.Query
	if in.Path != "" {
		task += "\nSearch only under: " + in.Path
	}
	return h.run(ctx, "search_code", in.Think, `Answer as a list of locations, one per line, in the form "path:line - what is there".
Only list locations you confirmed with grep or read_file. End with one sentence summarizing the answer.`, task, false)
}

// generate_tests

const testsDescription = `Have the local LLM agent write unit tests for one source file, run them and fix them until they pass, so you do not spend Claude tokens on routine test writing.

Use for: straightforward unit tests of pure or lightly coupled functions, following the project's existing test style.
Do not use for: tests that need complex fixtures, mocking strategy decisions, integration setups, or changes to non-test code.
Runs for targets in the same directory wait for each other; for several files, use run_parallel.

The agent only writes files and runs allow-listed test commands. Before keeping its work, read every file in files_written and run the tests yourself.`

// TestsInput is the input of the generate_tests tool.
type TestsInput struct {
	Target       string `json:"target" jsonschema:"Source file to test, relative to the project root"`
	Instructions string `json:"instructions,omitempty" jsonschema:"Extra guidance, e.g. which functions or edge cases to cover"`
	TestCommand  string `json:"test_command,omitempty" jsonschema:"Command that runs the tests, e.g. 'go test ./pkg/foo'; the agent picks one if empty"`
	Think        *bool  `json:"think,omitempty" jsonschema:"Let the local model reason before answering: more thorough but 2-5x slower. Omit to use the server default for this tool"`
}

func (h *handlers) generateTests(ctx context.Context, _ *mcp.CallToolRequest, in TestsInput) (*mcp.CallToolResult, AgentOutput, error) {
	if strings.TrimSpace(in.Target) == "" {
		return errorResult("target must not be empty"), AgentOutput{}, nil
	}
	// Tests in one directory often build together (a Go package, for one), so
	// a half-written file from one agent could break another's test run.
	unlock, err := h.dirLocks.lock(ctx, path.Dir(path.Clean(filepath.ToSlash(in.Target))))
	if err != nil {
		return errorResult(err.Error()), AgentOutput{}, nil
	}
	defer unlock()
	var task strings.Builder
	fmt.Fprintf(&task, "Write unit tests for %s.\n", in.Target)
	if in.Instructions != "" {
		fmt.Fprintf(&task, "Guidance: %s\n", in.Instructions)
	}
	if in.TestCommand != "" {
		fmt.Fprintf(&task, "Run the tests with: %s\n", in.TestCommand)
	}
	return h.run(ctx, "generate_tests", in.Think, `Steps: read the target file; look for existing tests nearby and follow their style, package and framework; write the test file with write_file; run the tests with run_command; if they fail, fix the tests (not the source file) and run again.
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

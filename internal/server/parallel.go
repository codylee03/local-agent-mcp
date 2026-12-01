package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/workspace"
)

// DefaultMaxParallel is used when Config.MaxParallel is not set.
const DefaultMaxParallel = 4

// maxParallelTasks bounds one run_parallel call.
const maxParallelTasks = 16

var readOnly = &mcp.ToolAnnotations{ReadOnlyHint: true, OpenWorldHint: boolPtr(false)}

func boolPtr(b bool) *bool { return &b }

// addParallel sets up the shared state that lets tool calls run at the same
// time, and registers run_parallel.
//
// The SDK already handles each tool call in its own goroutine, so parallel
// calls from Claude Code run concurrently. These guards keep that safe: a
// cap on calls using the model at once, file claims so two agents cannot
// write the same file, and one generate_tests run per target directory.
func addParallel(s *mcp.Server, h *handlers) {
	n := h.cfg.MaxParallel
	if n <= 0 {
		n = DefaultMaxParallel
	}
	h.slots = make(chan struct{}, n)
	h.claims = workspace.NewFileClaims()
	h.dirLocks = &keyedLocks{m: map[string]chan struct{}{}}

	mcp.AddTool(s, &mcp.Tool{Name: "run_parallel", Description: parallelDescription}, h.runParallel)
}

// acquireSlot waits for a free model slot. Calls beyond the limit queue
// rather than fail.
func (h *handlers) acquireSlot(ctx context.Context) (release func(), err error) {
	select {
	case h.slots <- struct{}{}:
		return func() { <-h.slots }, nil
	case <-ctx.Done():
		return nil, fmt.Errorf("cancelled while waiting for a free local agent: %w", ctx.Err())
	}
}

// keyedLocks is a set of mutexes by name whose Lock honors cancellation.
type keyedLocks struct {
	mu sync.Mutex
	m  map[string]chan struct{}
}

func (k *keyedLocks) lock(ctx context.Context, key string) (unlock func(), err error) {
	k.mu.Lock()
	ch, ok := k.m[key]
	if !ok {
		ch = make(chan struct{}, 1)
		k.m[key] = ch
	}
	k.mu.Unlock()
	select {
	case ch <- struct{}{}:
		return func() { <-ch }, nil
	case <-ctx.Done():
		return nil, fmt.Errorf("cancelled while waiting for another agent working in %s: %w", key, ctx.Err())
	}
}

// ---- run_parallel ----

const parallelDescription = `Run several local-agent tasks at the same time on the local GPU and get all results in one reply. Use it instead of calling the local-agent tools one after another when you have independent subtasks, e.g. summarize five packages, search for three unrelated things, or write tests for several files.

Each task names one of: summarize, search_code, generate_tests, delegate_task, with the same arguments that tool takes, including the optional "think" flag, so you can turn thinking on only for the tasks that need it. Tasks must not depend on each other's results. At most 16 tasks; the server runs a few at once and queues the rest.

generate_tests tasks must have different targets; targets in the same directory run one after another so their test runs do not collide, and no two agents can write the same file.

Returns each task's result in order. A task that succeeded carries that tool's own output (answer, confidence, stopped_early, files_written and the rest); one that failed carries an error instead. Check every result as you would a single call.`

// ParallelTask is one entry of run_parallel.
type ParallelTask struct {
	Tool      string         `json:"tool" jsonschema:"summarize, search_code, generate_tests or delegate_task"`
	Arguments map[string]any `json:"arguments" jsonschema:"The arguments that tool takes"`
}

// ParallelInput is the input of the run_parallel tool.
type ParallelInput struct {
	Tasks []ParallelTask `json:"tasks" jsonschema:"Independent tasks to run concurrently"`
}

// ParallelResult is the outcome of one task: the tool's structured output if
// it succeeded, the error text if it failed, never both. Claude Code reads
// the structured content of a result in place of its text, so also carrying
// each task's text here would put every answer in front of it twice.
type ParallelResult struct {
	Index   int    `json:"index" jsonschema:"Position in tasks, from 1"`
	Tool    string `json:"tool"`
	IsError bool   `json:"is_error"`
	Error   string `json:"error,omitempty" jsonschema:"Why the task failed; set only when is_error is true"`
	Output  any    `json:"output,omitempty" jsonschema:"The tool's structured output when the task succeeded, including answer and confidence"`
}

// ParallelOutput is the structured result of run_parallel.
type ParallelOutput struct {
	Results    []ParallelResult `json:"results"`
	Failed     int              `json:"failed"`
	DurationMs int64            `json:"duration_ms" jsonschema:"Wall time for all tasks"`
}

type taskFunc func(context.Context, json.RawMessage) (*mcp.CallToolResult, any, error)

// bindTask adapts a tool handler to take raw JSON arguments.
func bindTask[In, Out any](fn func(context.Context, *mcp.CallToolRequest, In) (*mcp.CallToolResult, Out, error)) taskFunc {
	return func(ctx context.Context, raw json.RawMessage) (*mcp.CallToolResult, any, error) {
		var in In
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&in); err != nil {
			return errorResult("invalid arguments: " + err.Error()), nil, nil
		}
		res, out, err := fn(ctx, nil, in)
		return res, out, err
	}
}

func (h *handlers) taskTools() map[string]taskFunc {
	return map[string]taskFunc{
		"delegate_task":  bindTask(h.delegate),
		"summarize":      bindTask(h.summarize),
		"search_code":    bindTask(h.searchCode),
		"generate_tests": bindTask(h.generateTests),
	}
}

func (h *handlers) runParallel(ctx context.Context, _ *mcp.CallToolRequest, in ParallelInput) (*mcp.CallToolResult, ParallelOutput, error) {
	if len(in.Tasks) == 0 {
		return errorResult("tasks must not be empty"), ParallelOutput{}, nil
	}
	if len(in.Tasks) > maxParallelTasks {
		return errorResult(fmt.Sprintf("at most %d tasks per call, got %d", maxParallelTasks, len(in.Tasks))), ParallelOutput{}, nil
	}
	tools := h.taskTools()
	raws := make([]json.RawMessage, len(in.Tasks))
	targets := map[string]int{}
	for i, t := range in.Tasks {
		if _, ok := tools[t.Tool]; !ok {
			return errorResult(fmt.Sprintf("task %d: unknown tool %q; use summarize, search_code, generate_tests or delegate_task", i+1, t.Tool)), ParallelOutput{}, nil
		}
		args := t.Arguments
		if args == nil {
			args = map[string]any{}
		}
		raw, err := json.Marshal(args)
		if err != nil {
			return errorResult(fmt.Sprintf("task %d: %v", i+1, err)), ParallelOutput{}, nil
		}
		raws[i] = raw
		if t.Tool == "generate_tests" {
			target, _ := args["target"].(string)
			key := path.Clean(filepath.ToSlash(target))
			if j, dup := targets[key]; dup && target != "" {
				return errorResult(fmt.Sprintf("tasks %d and %d both generate tests for %s; give each target once", j, i+1, target)), ParallelOutput{}, nil
			}
			targets[key] = i + 1
		}
	}

	start := time.Now()
	results := make([]ParallelResult, len(in.Tasks))
	texts := make([]string, len(in.Tasks)) // for the text content only
	var wg sync.WaitGroup
	for i, t := range in.Tasks {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r := ParallelResult{Index: i + 1, Tool: t.Tool}
			res, out, err := tools[t.Tool](ctx, raws[i])
			var text string
			if err != nil {
				text = err.Error()
			} else {
				text = resultText(res)
			}
			if err != nil || res.IsError {
				r.IsError, r.Error = true, text
			} else {
				r.Output = out
			}
			results[i], texts[i] = r, text
		}()
	}
	wg.Wait()

	out := ParallelOutput{Results: results, DurationMs: time.Since(start).Milliseconds()}
	var b strings.Builder
	for i, r := range results {
		status := ""
		if r.IsError {
			out.Failed++
			status = " (failed)"
		}
		fmt.Fprintf(&b, "## Task %d: %s%s\n\n%s\n\n", r.Index, r.Tool, status, texts[i])
	}
	fmt.Fprintf(&b, "[local-agent parallel tasks=%d failed=%d duration_ms=%d]", len(results), out.Failed, out.DurationMs)
	return textResult(b.String()), out, nil
}

func resultText(res *mcp.CallToolResult) string {
	var parts []string
	for _, c := range res.Content {
		if t, ok := c.(*mcp.TextContent); ok {
			parts = append(parts, t.Text)
		}
	}
	return strings.Join(parts, "\n")
}

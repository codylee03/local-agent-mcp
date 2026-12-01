// Package agent runs a tool-calling loop on the local model.
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/shared"

	"github.com/codylee03/local-agent-mcp/internal/llm"
)

// Tool is a function the local model may call.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any // JSON Schema of the arguments object
	Run         func(ctx context.Context, args json.RawMessage) (string, error)
}

// Result describes one finished agent run.
type Result struct {
	Answer           string
	Model            string
	Steps            int  // model calls made
	StoppedEarly     bool // step limit reached before the model finished
	PromptTokens     int64
	CompletionTokens int64
	Duration         time.Duration
}

// Agent drives the model through repeated tool calls.
type Agent struct {
	LLM      *llm.Client
	MaxSteps int
	// FollowUp, if set, is called with the final answer. A non-empty return
	// is sent as one more user message (no tools) and the reply is appended
	// to the answer. Used to recover a missing confidence line.
	FollowUp func(answer string) string
}

const finalNudge = "You have reached the step limit. Stop calling tools and give your best final answer now, noting anything you could not finish."

// Run gives the model a task and lets it call tools until it answers or the
// step limit is reached.
func (a *Agent) Run(ctx context.Context, system, task string, tools []Tool) (*Result, error) {
	start := time.Now()
	byName := make(map[string]Tool, len(tools))
	params := make([]openai.ChatCompletionToolParam, 0, len(tools))
	for _, t := range tools {
		byName[t.Name] = t
		params = append(params, openai.ChatCompletionToolParam{Function: shared.FunctionDefinitionParam{
			Name:        t.Name,
			Description: openai.String(t.Description),
			Parameters:  shared.FunctionParameters(t.Parameters),
		}})
	}
	maxSteps := a.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 15
	}

	messages := []openai.ChatCompletionMessageParamUnion{
		openai.SystemMessage(system),
		openai.UserMessage(task),
	}
	res := &Result{}
	for {
		toolsForCall := params
		if res.Steps == maxSteps {
			// Out of steps: ask for an answer and offer no tools.
			res.StoppedEarly = true
			messages = append(messages, openai.UserMessage(finalNudge))
			toolsForCall = nil
		}
		resp, err := a.LLM.Chat(ctx, messages, toolsForCall)
		if err != nil {
			return nil, err
		}
		res.Steps++
		res.Model = resp.Model
		res.PromptTokens += resp.Usage.PromptTokens
		res.CompletionTokens += resp.Usage.CompletionTokens

		msg := resp.Choices[0].Message
		if len(msg.ToolCalls) == 0 || toolsForCall == nil {
			res.Answer = llm.CleanAnswer(msg.Content)
			if a.FollowUp != nil {
				if prompt := a.FollowUp(res.Answer); prompt != "" {
					a.followUp(ctx, res, append(messages, msg.ToParam()), prompt)
				}
			}
			res.Duration = time.Since(start)
			return res, nil
		}

		messages = append(messages, msg.ToParam())
		for _, call := range msg.ToolCalls {
			out := runTool(ctx, byName, call.Function.Name, call.Function.Arguments)
			messages = append(messages, openai.ToolMessage(out, call.ID))
		}
	}
}

// followUp makes one extra tool-less call and appends its reply. Failures
// are logged and ignored: the main answer is already in hand.
func (a *Agent) followUp(ctx context.Context, res *Result, messages []openai.ChatCompletionMessageParamUnion, prompt string) {
	resp, err := a.LLM.Chat(ctx, append(messages, openai.UserMessage(prompt)), nil)
	if err != nil {
		log.Printf("follow-up failed: %v", err)
		return
	}
	res.Steps++
	res.PromptTokens += resp.Usage.PromptTokens
	res.CompletionTokens += resp.Usage.CompletionTokens
	if extra := llm.CleanAnswer(resp.Choices[0].Message.Content); extra != "" {
		res.Answer += "\n" + extra
	}
}

// runTool executes one call. Errors go back to the model as text so it can
// correct itself instead of aborting the run.
func runTool(ctx context.Context, tools map[string]Tool, name, args string) string {
	t, ok := tools[name]
	if !ok {
		return fmt.Sprintf("error: unknown tool %q", name)
	}
	if args == "" {
		args = "{}"
	}
	if !json.Valid([]byte(args)) {
		return "error: arguments are not valid JSON"
	}
	out, err := t.Run(ctx, json.RawMessage(args))
	log.Printf("tool %s %s -> err=%v", name, truncate(args, 200), err)
	if err != nil {
		return "error: " + err.Error()
	}
	return out
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

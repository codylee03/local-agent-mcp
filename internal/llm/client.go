// Package llm wraps the OpenAI-compatible API exposed by vLLM.
package llm

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

// Config holds connection settings for the vLLM server.
type Config struct {
	BaseURL   string        // e.g. http://localhost:8000/v1
	APIKey    string        // vLLM --api-key value; any string if unset on the server
	Model     string        // model name; auto-detected from /models when empty
	MaxTokens int64         // upper bound on generated tokens per request
	Timeout   time.Duration // per-request timeout
	// EnableThinking controls the chat template's enable_thinking flag
	// (Qwen3 and similar). Templates that do not use it ignore it.
	EnableThinking bool
}

// Client talks to a single vLLM endpoint. It is safe for concurrent use.
type Client struct {
	api openai.Client
	cfg Config

	detected *detectedModel // shared by copies from WithThinking
}

// detectedModel caches the model name read from /models. Concurrent first
// calls may detect it at once, so it is guarded.
type detectedModel struct {
	mu   sync.Mutex
	name string
}

// Result is the outcome of one completion.
type Result struct {
	Content          string
	Model            string
	PromptTokens     int64
	CompletionTokens int64
	Duration         time.Duration
}

// New creates a client. It does not contact the server.
func New(cfg Config) *Client {
	if cfg.APIKey == "" {
		cfg.APIKey = "EMPTY"
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Minute
	}
	api := openai.NewClient(
		option.WithBaseURL(cfg.BaseURL),
		option.WithAPIKey(cfg.APIKey),
		option.WithMaxRetries(1),
	)
	return &Client{api: api, cfg: cfg, detected: &detectedModel{}}
}

// WithThinking returns a client that shares this one's connection but sends
// the given enable_thinking flag.
func (c *Client) WithThinking(on bool) *Client {
	cp := *c
	cp.cfg.EnableThinking = on
	return &cp
}

// Model returns the configured model, asking the server for its first model
// when none was configured.
func (c *Client) Model(ctx context.Context) (string, error) {
	if c.cfg.Model != "" {
		return c.cfg.Model, nil
	}
	c.detected.mu.Lock()
	defer c.detected.mu.Unlock()
	if c.detected.name != "" {
		return c.detected.name, nil
	}
	page, err := c.api.Models.List(ctx)
	if err != nil {
		return "", fmt.Errorf("list models at %s: %w", c.cfg.BaseURL, err)
	}
	if len(page.Data) == 0 {
		return "", errors.New("vLLM server reports no models; set VLLM_MODEL")
	}
	c.detected.name = page.Data[0].ID
	return c.detected.name, nil
}

// Chat sends one chat completion request. tools may be nil.
func (c *Client) Chat(ctx context.Context, messages []openai.ChatCompletionMessageParamUnion, tools []openai.ChatCompletionToolParam) (*openai.ChatCompletion, error) {
	model, err := c.Model(ctx)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, c.cfg.Timeout)
	defer cancel()

	params := openai.ChatCompletionNewParams{
		Model:    model,
		Messages: messages,
		Tools:    tools,
	}
	if c.cfg.MaxTokens > 0 {
		params.MaxTokens = openai.Int(c.cfg.MaxTokens)
	}
	opts := []option.RequestOption{
		option.WithJSONSet("chat_template_kwargs", map[string]any{"enable_thinking": c.cfg.EnableThinking}),
	}

	resp, err := c.api.Chat.Completions.New(ctx, params, opts...)
	if err != nil {
		return nil, fmt.Errorf("chat completion: %w", err)
	}
	if len(resp.Choices) == 0 {
		return nil, errors.New("chat completion returned no choices")
	}
	return resp, nil
}

// Complete sends a system and user prompt and returns the reply text.
func (c *Client) Complete(ctx context.Context, system, user string) (*Result, error) {
	start := time.Now()
	resp, err := c.Chat(ctx, []openai.ChatCompletionMessageParamUnion{
		openai.SystemMessage(system),
		openai.UserMessage(user),
	}, nil)
	if err != nil {
		return nil, err
	}
	return &Result{
		Content:          CleanAnswer(resp.Choices[0].Message.Content),
		Model:            resp.Model,
		PromptTokens:     resp.Usage.PromptTokens,
		CompletionTokens: resp.Usage.CompletionTokens,
		Duration:         time.Since(start),
	}, nil
}

var thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>`)

// CleanAnswer removes reasoning blocks that leak into content when vLLM runs
// without a reasoning parser, and trims surrounding whitespace.
func CleanAnswer(s string) string {
	return strings.TrimSpace(thinkBlock.ReplaceAllString(s, ""))
}

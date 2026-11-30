// Command local-agent-mcp is an MCP server (stdio) that lets Claude Code
// delegate tasks to a local LLM served by vLLM.
package main

import (
	"context"
	"log"
	"os"
	"strconv"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
	"github.com/codylee03/local-agent-mcp/internal/server"
)

func main() {
	// stdout carries the MCP protocol; logs must go to stderr.
	log.SetOutput(os.Stderr)
	log.SetPrefix("local-agent-mcp: ")

	cfg := llm.Config{
		BaseURL:   getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
		APIKey:    os.Getenv("VLLM_API_KEY"),
		Model:     os.Getenv("VLLM_MODEL"),
		MaxTokens: int64(getenvInt("VLLM_MAX_TOKENS", 4096)),
		Timeout:   time.Duration(getenvInt("VLLM_TIMEOUT_SECONDS", 300)) * time.Second,
	}

	s := server.New(llm.New(cfg))
	if err := s.Run(context.Background(), &mcp.StdioTransport{}); err != nil {
		log.Fatal(err)
	}
}

func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func getenvInt(key string, def int) int {
	v := os.Getenv(key)
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		log.Fatalf("%s must be an integer, got %q", key, v)
	}
	return n
}

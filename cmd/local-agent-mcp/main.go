// Command local-agent-mcp is an MCP server (stdio) that lets Claude Code
// delegate tasks to a local LLM served by vLLM.
package main

import (
	"context"
	"log"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/codylee03/local-agent-mcp/internal/llm"
	"github.com/codylee03/local-agent-mcp/internal/server"
)

const defaultAllowedCommands = "go test,go vet,go build,npm test,npx jest,npx vitest,pytest,python -m pytest,cargo test,make test"

func main() {
	// stdout carries the MCP protocol; logs must go to stderr.
	log.SetOutput(os.Stderr)
	log.SetPrefix("local-agent-mcp: ")

	cfg := llm.Config{
		BaseURL:        getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
		APIKey:         os.Getenv("VLLM_API_KEY"),
		Model:          os.Getenv("VLLM_MODEL"),
		MaxTokens:      int64(getenvInt("VLLM_MAX_TOKENS", 4096)),
		Timeout:        time.Duration(getenvInt("VLLM_TIMEOUT_SECONDS", 300)) * time.Second,
		EnableThinking: getenvBool("VLLM_ENABLE_THINKING", false),
	}

	// Claude Code starts stdio servers in the project directory.
	root := os.Getenv("AGENT_ROOT")
	if root == "" {
		wd, err := os.Getwd()
		if err != nil {
			log.Fatal(err)
		}
		root = wd
	}

	s := server.New(llm.New(cfg), server.Config{
		Root:            root,
		AllowedCommands: strings.Split(getenv("AGENT_ALLOWED_COMMANDS", defaultAllowedCommands), ","),
		MaxSteps:        getenvInt("AGENT_MAX_STEPS", 15),
		MaxParallel:     getenvInt("AGENT_MAX_PARALLEL", server.DefaultMaxParallel),
	})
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

func getenvBool(key string, def bool) bool {
	v := os.Getenv(key)
	if v == "" {
		return def
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		log.Fatalf("%s must be true or false, got %q", key, v)
	}
	return b
}

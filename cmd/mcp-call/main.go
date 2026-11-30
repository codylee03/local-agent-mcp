// Command mcp-call starts the local-agent-mcp server over stdio, calls one
// tool and prints the result. It is a smoke-test helper, e.g.:
//
//	go run ./cmd/mcp-call search_code '{"query":"where is ParseConfig defined"}'
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/exec"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		log.Fatal("usage: mcp-call <tool> ['<json arguments>']   (set SERVER to the server binary, default bin/local-agent-mcp)")
	}
	args := map[string]any{}
	if len(os.Args) > 2 {
		if err := json.Unmarshal([]byte(os.Args[2]), &args); err != nil {
			log.Fatalf("arguments must be a JSON object: %v", err)
		}
	}
	bin := os.Getenv("SERVER")
	if bin == "" {
		bin = "bin/local-agent-mcp"
	}
	cmd := exec.Command(bin)
	cmd.Stderr = os.Stderr // server logs, including each tool the agent calls

	ctx := context.Background()
	cs, err := mcp.NewClient(&mcp.Implementation{Name: "mcp-call", Version: "0"}, nil).
		Connect(ctx, &mcp.CommandTransport{Command: cmd}, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer cs.Close()

	res, err := cs.CallTool(ctx, &mcp.CallToolParams{Name: os.Args[1], Arguments: args})
	if err != nil {
		log.Fatal(err)
	}
	for _, c := range res.Content {
		if t, ok := c.(*mcp.TextContent); ok {
			fmt.Println(t.Text)
		}
	}
	if res.StructuredContent != nil {
		b, _ := json.MarshalIndent(res.StructuredContent, "", "  ")
		fmt.Fprintf(os.Stderr, "\n--- structured ---\n%s\n", b)
	}
	if res.IsError {
		os.Exit(1)
	}
}

// Command mcp-call starts the local-agent-mcp server over stdio, calls one
// tool and prints the result. It is a smoke-test helper, e.g.:
//
//	go run ./cmd/mcp-call search_code '{"query":"where is ParseConfig defined"}'
//	go run ./cmd/mcp-call -v search_code '{"query":"..."}'   # also show server logs
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func main() {
	log.SetFlags(0)
	verbose := flag.Bool("v", false, "show server logs, including each tool the agent calls")
	flag.Parse()
	if flag.NArg() < 1 {
		log.Fatal("usage: mcp-call [-v] <tool> ['<json arguments>']   (set SERVER to the server binary, default bin/local-agent-mcp)")
	}
	tool := flag.Arg(0)
	args := map[string]any{}
	if flag.NArg() > 1 {
		if err := json.Unmarshal([]byte(flag.Arg(1)), &args); err != nil {
			log.Fatalf("arguments must be a JSON object: %v", err)
		}
	}
	bin := os.Getenv("SERVER")
	if bin == "" {
		bin = "bin/local-agent-mcp"
	}
	cmd := exec.Command(bin)
	if *verbose {
		cmd.Stderr = os.Stderr // server logs, including each tool the agent calls
	}

	ctx := context.Background()
	cs, err := mcp.NewClient(&mcp.Implementation{Name: "mcp-call", Version: "0"}, nil).
		Connect(ctx, &mcp.CommandTransport{Command: cmd}, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer cs.Close()

	res, err := cs.CallTool(ctx, &mcp.CallToolParams{Name: tool, Arguments: args})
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
		fmt.Printf("\n--- structured ---\n%s\n", b)
	}
	if res.IsError {
		os.Exit(1)
	}
}

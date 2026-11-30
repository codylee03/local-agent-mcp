package agent

import (
	"context"
	"encoding/json"

	"github.com/codylee03/local-agent-mcp/internal/workspace"
)

func obj(props map[string]any, required ...string) map[string]any {
	s := map[string]any{"type": "object", "properties": props}
	if len(required) > 0 {
		s["required"] = required
	}
	return s
}

func str(desc string) map[string]any  { return map[string]any{"type": "string", "description": desc} }
func num(desc string) map[string]any  { return map[string]any{"type": "integer", "description": desc} }
func flag(desc string) map[string]any { return map[string]any{"type": "boolean", "description": desc} }

// bind decodes JSON arguments into T and calls fn.
func bind[T any](fn func(context.Context, T) (string, error)) func(context.Context, json.RawMessage) (string, error) {
	return func(ctx context.Context, raw json.RawMessage) (string, error) {
		var v T
		if err := json.Unmarshal(raw, &v); err != nil {
			return "", err
		}
		return fn(ctx, v)
	}
}

// ReadTools are the read-only tools: read_file, list_dir, grep.
func ReadTools(ws *workspace.Workspace) []Tool {
	return []Tool{
		{
			Name:        "read_file",
			Description: "Read a text file. Lines are numbered. Large files are returned in pages; use offset to continue.",
			Parameters: obj(map[string]any{
				"path":   str("File path relative to the project root"),
				"offset": num("First line to return, starting at 1 (default 1)"),
				"limit":  num("Maximum lines to return (default and max 400)"),
			}, "path"),
			Run: bind(func(_ context.Context, a struct {
				Path   string `json:"path"`
				Offset int    `json:"offset"`
				Limit  int    `json:"limit"`
			}) (string, error) {
				return ws.ReadFile(a.Path, a.Offset, a.Limit)
			}),
		},
		{
			Name:        "list_dir",
			Description: "List files in a directory. Directories end with '/'. Common dependency and build directories are skipped.",
			Parameters: obj(map[string]any{
				"path":      str("Directory relative to the project root (default '.')"),
				"recursive": flag("List subdirectories too (default false)"),
			}),
			Run: bind(func(_ context.Context, a struct {
				Path      string `json:"path"`
				Recursive bool   `json:"recursive"`
			}) (string, error) {
				return ws.ListDir(a.Path, a.Recursive)
			}),
		},
		{
			Name:        "grep",
			Description: "Search file contents with a regular expression (Go RE2 syntax). Returns 'path:line: text' for each match.",
			Parameters: obj(map[string]any{
				"pattern": str("Regular expression to search for"),
				"path":    str("Directory or file to search, relative to the project root (default '.')"),
				"glob":    str("Only search files whose name matches this glob, e.g. '*.go'"),
			}, "pattern"),
			Run: bind(func(_ context.Context, a struct {
				Pattern string `json:"pattern"`
				Path    string `json:"path"`
				Glob    string `json:"glob"`
			}) (string, error) {
				return ws.Grep(a.Pattern, a.Path, a.Glob)
			}),
		},
	}
}

// WriteTools are the tools that change things: write_file, run_command.
func WriteTools(ws *workspace.Workspace) []Tool {
	return []Tool{
		{
			Name:        "write_file",
			Description: "Create or overwrite a file with the given content. Parent directories are created.",
			Parameters: obj(map[string]any{
				"path":    str("File path relative to the project root"),
				"content": str("Full file content"),
			}, "path", "content"),
			Run: bind(func(_ context.Context, a struct {
				Path    string `json:"path"`
				Content string `json:"content"`
			}) (string, error) {
				return ws.WriteFile(a.Path, a.Content)
			}),
		},
		{
			Name:        "run_command",
			Description: "Run an allow-listed command (such as a test runner) in the project root. No shell: pipes, redirects and && are rejected.",
			Parameters: obj(map[string]any{
				"command": str("The command line, e.g. 'go test ./pkg/...'"),
			}, "command"),
			Run: bind(func(ctx context.Context, a struct {
				Command string `json:"command"`
			}) (string, error) {
				return ws.RunCommand(ctx, a.Command)
			}),
		},
	}
}

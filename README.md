# local-agent-mcp

An MCP server that lets Claude Code delegate simple or high-volume subtasks to a local LLM served by [vLLM](https://github.com/vllm-project/vllm).

Status: all four plan steps done. Besides a plain `delegate_task`, three agent tools (`summarize`, `search_code`, `generate_tests`) run a tool-calling loop on the local model, which reads, searches and (for tests) writes files in the project itself. The server tells Claude Code when to delegate and every result carries a confidence rating for Claude to check.

## How it works

```
Claude Code ──MCP──▶ local-agent-mcp ──OpenAI API──▶ vLLM
                         │  ▲
                         ▼  │ tool results
                  read_file · list_dir · grep · write_file · run_command
                  (sandboxed to the project directory)
```

Each agent tool sends the task to the model with a set of internal tools. The model calls tools, sees their output and repeats until it answers or hits `AGENT_MAX_STEPS`; at the limit it is asked for a final answer and the result is marked `stopped_early`.

## Requirements

- Go 1.25+
- A running vLLM server with its OpenAI-compatible API. The agent tools need tool calling enabled, e.g.
  `vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes` (pick the parser for your model).

## Build

```sh
go build -o bin/local-agent-mcp ./cmd/local-agent-mcp
```

## Configuration

All settings are environment variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | vLLM OpenAI-compatible endpoint |
| `VLLM_MODEL` | first model from `/v1/models` | Model name to use |
| `VLLM_API_KEY` | `EMPTY` | Value of vLLM's `--api-key`, if set |
| `VLLM_MAX_TOKENS` | `4096` | Max generated tokens per call |
| `VLLM_TIMEOUT_SECONDS` | `300` | Per-call timeout |
| `VLLM_ENABLE_THINKING` | `summarize` | Tools whose calls set the chat template's `enable_thinking` (Qwen3 and similar): `true` for all, `false` for none, or a comma-separated list such as `summarize,search_code`. In our eval, thinking fixed summaries that missed key APIs but made other tools 2 to 5 times slower without improving them. |
| `AGENT_ROOT` | current directory | Project directory the agent may access |
| `AGENT_MAX_STEPS` | `15` | Model calls per agent run |
| `AGENT_MAX_PARALLEL` | `4` | Tool calls using the model at once; more wait in a queue |
| `AGENT_ALLOWED_COMMANDS` | `go test,go vet,go build,npm test,npx jest,npx vitest,pytest,python -m pytest,cargo test,make test` | Comma-separated command prefixes `run_command` accepts |

Claude Code starts stdio MCP servers in the project directory, so `AGENT_ROOT` normally needs no setting.

## Add to Claude Code

```sh
claude mcp add local-agent \
  -e VLLM_BASE_URL=http://localhost:8000/v1 \
  -- /absolute/path/to/bin/local-agent-mcp
claude mcp list   # should show: local-agent ... Connected
```

Add `-s user` to make it available in every project.

## Tools

### `delegate_task`

| Argument | Required | Description |
| --- | --- | --- |
| `task` | yes | What the local model should do |
| `context` | no | Text, code or data the task needs; the local model sees nothing else |

Single model call with no tools. Returns the answer as text, plus structured output with `model`, `prompt_tokens`, `completion_tokens` and `duration_ms`.

### Agent tools

| Tool | Arguments | Internal tools |
| --- | --- | --- |
| `summarize` | `paths` and/or `text`, optional `focus` | read_file, list_dir, grep |
| `search_code` | `query`, optional `path` | read_file, list_dir, grep |
| `generate_tests` | `target`, optional `instructions`, `test_command` | all, including write_file and run_command |

Every tool, and every `run_parallel` task, also takes an optional `think` boolean that overrides `VLLM_ENABLE_THINKING` for that call, so Claude can turn thinking on only where it helps (for example when retrying a low-confidence result). The footer and the `thinking` output field show which mode ran.

All return the answer as text plus structured output: `answer`, `model`, `steps`, `stopped_early`, `files_read`, `files_written`, `commands_run`, token counts and `duration_ms`.

### `run_parallel` and running agents at the same time

Several agents can run at once. Every tool call is handled in its own goroutine, so parallel calls from Claude Code overlap, and `run_parallel` fans a list of independent tasks out to concurrent agents in one call:

```json
{"tasks": [
  {"tool": "summarize",      "arguments": {"paths": ["internal/agent"]}},
  {"tool": "search_code",    "arguments": {"query": "where the vLLM timeout is set"}},
  {"tool": "generate_tests", "arguments": {"target": "internal/server/confidence.go"}}
]}
```

It returns each task's result in order (with its own confidence footer) and a `[local-agent parallel tasks=3 failed=0 duration_ms=...]` line. A task that fails does not stop the others. Up to 16 tasks per call.

The structured result holds each answer once: a task that succeeded has the tool's own `output` (answer, confidence, `files_written` and the rest), one that failed has an `error`. Claude Code reads the structured result instead of the text, so repeating each task's text there would make Claude read every answer twice.

Safety when agents overlap:

- At most `AGENT_MAX_PARALLEL` calls use the model at once, across `run_parallel` and separate calls; the rest queue. vLLM batches concurrent requests, so a few at once is usually much faster in total than one after another.
- No two running agents can write the same file: the second gets an error and must pick another name.
- `generate_tests` runs for targets in the same directory wait for each other, because tests there often build together (a Go package) and one agent's half-written file could break another's test run. `run_parallel` rejects the same target twice.
- `delegate_task`, `summarize` and `search_code` are marked read-only (`readOnlyHint`), which lets clients run several of them at once.

### Delegation policy and confidence

The server sends Claude Code [instructions](internal/server/server.go) at startup describing what to delegate, what to keep, and how to check results; each tool description repeats its own use and do-not-use cases. For a stronger nudge, copy [docs/CLAUDE.md.example](docs/CLAUDE.md.example) into your project's `CLAUDE.md`.

The local model ends every answer with a `CONFIDENCE: high|medium|low - reason` line. The server strips it out into the `confidence` and `confidence_note` fields (forcing `low` when the run hit the step limit) and appends a footer Claude always sees:

```
[local-agent confidence=medium steps=5 stopped_early=false files_read=2 files_written=0]
```

### Sandbox

- Paths are resolved inside the project root; `..` cannot climb out and symlinks pointing outside are refused.
- `.git`, `node_modules`, `vendor`, `.venv`, `dist`, `build`, `target`, `bin` are skipped when listing and searching.
- `run_command` runs without a shell, rejects shell syntax, and only accepts the allow-listed prefixes.

## Test

```sh
go test ./...
```

The tests use a fake vLLM HTTP server, so they need no GPU.

To try a tool against your real vLLM without Claude Code:

```sh
go build -o bin/local-agent-mcp ./cmd/local-agent-mcp
go run ./cmd/mcp-call search_code '{"query":"where is the agent loop"}'
```

`mcp-call` calls `run_parallel` the same way, with a `tasks` list.

Add `-v` to also see the server's logs, including each internal tool call (`go run ./cmd/mcp-call -v search_code ...`). Claude Code never shows these logs to the model.

## Evaluate

`cmd/eval` runs 15 fixed tasks through the server against your vLLM and grades them automatically:

- 6 `search_code` and 3 `summarize` tasks on a copy of `net/http` from your Go installation, graded by expected file names and identifiers in the answer
- 3 `generate_tests` tasks on a tiny embedded module, graded by: a `_test.go` file was written, no other file changed, and the tests pass
- 3 `delegate_task` text tasks (JSON to YAML, commit message, extracting names)

```sh
go build -o bin/local-agent-mcp ./cmd/local-agent-mcp
go run ./cmd/eval                 # writes eval-report.md
go run ./cmd/eval -only search    # a subset
```

The report shows pass rate per tool, steps and time, local token use against what Claude receives, whether `high` confidence actually predicts a pass, and every answer. Use it to decide which tools to trust and to tune prompts or `docs/CLAUDE.md.example`. Every task runs in a fresh temporary copy, so nothing in your checkout changes.


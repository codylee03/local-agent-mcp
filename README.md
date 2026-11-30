# local-agent-mcp

An MCP server that lets Claude Code delegate simple or high-volume subtasks to a local LLM served by [vLLM](https://github.com/vllm-project/vllm).

Status: step 1 of the plan. One tool, `delegate_task`, sends a self-contained task to the local model and returns its answer. A tool-using agent loop, task-specific tools and delegation guidance come next.

## Requirements

- Go 1.25+
- A running vLLM server with its OpenAI-compatible API (for example `vllm serve <model>`)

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

Returns the answer as text, plus structured output with `model`, `prompt_tokens`, `completion_tokens` and `duration_ms`.

## Test

```sh
go test ./...
```

The tests use a fake vLLM HTTP server, so they need no GPU.

# AgentBench

A lightweight LLM agent evaluation service built with FastAPI, vLLM, PyTorch, and SQLite. It scores tool calls, instruction following, reasoning, and task completion, and stores responses with execution traces.

## Setup

```bash
pip install -r requirements.txt
export MODEL_NAME=facebook/opt-125m
uvicorn app.main:app --reload
```

Set `MODEL_NAME` to another checkpoint supported by vLLM. The model loads on the first request, and hardware requirements depend on the checkpoint.

## Evaluate one task

Send a request to `POST /evaluate`:

```json
{
  "prompt": "Return a JSON tool call for searching the web.",
  "task_type": "tool_use",
  "expected": {
    "tool": "search",
    "arguments": {
      "query": "latest papers on agent evaluation"
    }
  },
  "max_tokens": 128
}
```

For `instruction_following`, `reasoning`, and `task_completion`, provide an `expected` string. Tool-use tasks are checked for a valid JSON object with a tool name and arguments, and can optionally be checked against an expected tool call.

## Run a benchmark

Send up to 100 tasks to `POST /benchmark`:

```json
{
  "name": "agent-baseline",
  "tasks": [
    {
      "prompt": "Return a JSON tool call for searching the web.",
      "task_type": "tool_use",
      "expected": {
        "tool": "search",
        "arguments": {"query": "agents"}
      }
    },
    {
      "prompt": "Reply with exactly: completed",
      "task_type": "task_completion",
      "expected": "completed"
    }
  ]
}
```

The response includes a benchmark ID, per-task results, and aggregate metrics.

## Results

- `GET /runs` returns recent evaluations and traces.
- `GET /runs?benchmark_id=<id>` filters runs to one benchmark.
- `GET /summary` returns aggregate metrics for recent runs.
- `GET /summary?benchmark_id=<id>` summarizes one benchmark.

Scores are deterministic reference-based checks. The summary reports success rate, mean score, mean latency, generated token count, failure categories, and per-task-type results. Generated tokens are reported as a cost proxy, not a monetary estimate.

SQLite stores each response, score, model name, benchmark ID, failure category, latency, token count, and execution trace.

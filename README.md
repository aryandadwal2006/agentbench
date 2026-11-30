# AgentBench

A small evaluation service for comparing LLM agent responses across tool use, instruction following, reasoning, and task completion.

## Setup

```bash
pip install -r requirements.txt
```

Set the model used by vLLM:

```bash
export MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
```

Start the API:

```bash
uvicorn app.main:app --reload
```

The first evaluation loads the model through vLLM. Model availability and GPU memory depend on the selected checkpoint.

## API

Send an evaluation task to `POST /evaluate`:

```json
{
  "prompt": "Return a JSON tool call for searching the web.",
  "task_type": "tool_use",
  "max_tokens": 128
}
```

Supported task types are `tool_use`, `instruction_following`, `reasoning`, and `task_completion`. Non-tool tasks can include an `expected` answer for automatic scoring.

- `GET /runs` returns stored evaluations and execution traces.
- `GET /summary` returns aggregate scores for recent runs.

Each evaluation stores its model, response, score, latency, generated token count, and trace in SQLite.

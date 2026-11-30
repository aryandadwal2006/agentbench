import json

import torch


TASK_TYPES = {"tool_use", "instruction_following", "reasoning", "task_completion"}


def normalize(value):
    return " ".join(value.casefold().split())


def evaluate_response(task_type, response, expected=None):
    if task_type == "tool_use":
        raw = response.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            action = json.loads(raw)
        except (ValueError, TypeError):
            return 0.0, "invalid_tool_call"

        if not isinstance(action, dict):
            return 0.0, "invalid_tool_call"
        if not isinstance(action.get("tool"), str) or not action["tool"].strip():
            return 0.0, "missing_tool"
        if not isinstance(action.get("arguments"), dict):
            return 0.0, "invalid_arguments"

        if isinstance(expected, dict):
            expected_tool = expected.get("tool")
            expected_args = expected.get("arguments", {})
            if expected_tool and action["tool"] != expected_tool:
                return 0.0, "wrong_tool"
            if isinstance(expected_args, dict) and any(
                action["arguments"].get(key) != value
                for key, value in expected_args.items()
            ):
                return 0.0, "wrong_arguments"
        return 1.0, None

    if expected is None or not isinstance(expected, str):
        return 0.0, "missing_reference"

    actual = normalize(response)
    target = normalize(expected)
    if task_type == "instruction_following":
        passed = bool(target) and target in actual
        return (1.0, None) if passed else (0.0, "instruction_not_followed")
    if task_type in {"reasoning", "task_completion"}:
        passed = actual == target
        failure = "incorrect_reasoning" if task_type == "reasoning" else "task_incomplete"
        return (1.0, None) if passed else (0.0, failure)
    raise ValueError(f"Unknown task type: {task_type}")


def reward(task_type, response, expected=None):
    return evaluate_response(task_type, response, expected)[0]


def summarize(records):
    if not records:
        return {
            "count": 0,
            "success_rate": 0.0,
            "mean_score": 0.0,
            "mean_latency_ms": 0.0,
            "generated_tokens": 0,
            "failures": {},
            "by_task_type": {}
        }

    scores = torch.tensor([item["score"] for item in records], dtype=torch.float32)
    latencies = torch.tensor([item["latency_ms"] for item in records], dtype=torch.float32)
    tokens = sum(item["generated_tokens"] for item in records)
    failures = {}
    for item in records:
        category = item.get("failure_category")
        if category:
            failures[category] = failures.get(category, 0) + 1

    by_task_type = {}
    for task_type in sorted({item["task_type"] for item in records}):
        group = [item for item in records if item["task_type"] == task_type]
        group_scores = torch.tensor([item["score"] for item in group], dtype=torch.float32)
        by_task_type[task_type] = {
            "count": len(group),
            "success_rate": (group_scores >= 1.0).float().mean().item(),
            "mean_score": group_scores.mean().item()
        }

    return {
        "count": len(records),
        "success_rate": (scores >= 1.0).float().mean().item(),
        "mean_score": scores.mean().item(),
        "mean_latency_ms": latencies.mean().item(),
        "generated_tokens": tokens,
        "failures": failures,
        "by_task_type": by_task_type
    }

import json

import torch


TASK_TYPES = {"tool_use", "instruction_following", "reasoning", "task_completion"}


def reward(task_type, response, expected=None):
    if task_type == "tool_use":
        try:
            action = json.loads(response)
            return float(
                isinstance(action, dict)
                and isinstance(action.get("tool"), str)
                and isinstance(action.get("arguments", {}), dict)
            )
        except (ValueError, TypeError):
            return 0.0

    if expected is None:
        return 0.0

    actual = response.strip().lower()
    target = expected.strip().lower()

    if task_type == "instruction_following":
        return float(target in actual)
    if task_type in {"reasoning", "task_completion"}:
        return float(actual == target)
    raise ValueError(f"Unknown task type: {task_type}")


def summarize(scores):
    values = torch.tensor(scores, dtype=torch.float32)
    if values.numel() == 0:
        return {"count": 0, "success_rate": 0.0, "mean_score": 0.0}
    return {
        "count": values.numel(),
        "success_rate": (values >= 1.0).float().mean().item(),
        "mean_score": values.mean().item()
    }

import time

from app.db import save_evaluation
from app.evaluator import reward
from app.model import ModelRunner


class EvaluationService:
    def __init__(self):
        self.runner = ModelRunner()

    def evaluate(self, task):
        prompt = task.prompt
        started = time.perf_counter()
        response, token_count = self.runner.generate(prompt, task.max_tokens)
        latency = (time.perf_counter() - started) * 1000
        score = reward(task.task_type, response, task.expected)

        trace = [
            {"event": "task_received", "task_type": task.task_type},
            {"event": "model_response", "response": response},
            {"event": "evaluation", "score": score}
        ]

        record = {
            "model": self.runner.model_name,
            "task_type": task.task_type,
            "prompt": prompt,
            "response": response,
            "score": score,
            "latency_ms": latency,
            "cost_tokens": token_count,
            "trace": trace
        }
        record["id"] = save_evaluation(record)
        return record

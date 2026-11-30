import time

from app.db import save_evaluation
from app.evaluator import evaluate_response
from app.model import ModelRunner


class EvaluationService:
    def __init__(self):
        self.runner = ModelRunner()

    def evaluate(self, task, benchmark_id=None):
        started = time.perf_counter()
        response, token_count = self.runner.generate(task.prompt, task.max_tokens)
        latency = (time.perf_counter() - started) * 1000
        score, failure_category = evaluate_response(
            task.task_type, response, task.expected
        )

        trace = [
            {"event": "task_received", "task_type": task.task_type},
            {"event": "generation_completed", "model": self.runner.model_name,
             "latency_ms": latency, "generated_tokens": token_count},
            {"event": "evaluation_completed", "score": score,
             "failure_category": failure_category}
        ]

        record = {
            "model": self.runner.model_name,
            "task_type": task.task_type,
            "prompt": task.prompt,
            "response": response,
            "score": score,
            "latency_ms": latency,
            "generated_tokens": token_count,
            "benchmark_id": benchmark_id,
            "failure_category": failure_category,
            "trace": trace
        }
        record["id"] = save_evaluation(record)
        return record

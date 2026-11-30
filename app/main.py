from contextlib import asynccontextmanager
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.db import get_evaluations, initialize
from app.evaluator import summarize
from app.service import EvaluationService


service = EvaluationService()


class EvaluationTask(BaseModel):
    prompt: str = Field(min_length=1)
    task_type: Literal[
        "tool_use", "instruction_following", "reasoning", "task_completion"
    ]
    expected: str | dict[str, Any] | None = None
    max_tokens: int = Field(default=256, ge=1, le=2048)


class BenchmarkRequest(BaseModel):
    name: str = "benchmark"
    tasks: list[EvaluationTask] = Field(min_length=1, max_length=100)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize()
    yield


app = FastAPI(title="AgentBench", lifespan=lifespan)


@app.post("/evaluate")
def evaluate(task: EvaluationTask):
    try:
        return service.evaluate(task)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model evaluation failed") from exc


@app.post("/benchmark")
def benchmark(request: BenchmarkRequest):
    benchmark_id = uuid4().hex
    try:
        records = [service.evaluate(task, benchmark_id) for task in request.tasks]
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Benchmark execution failed") from exc
    return {
        "benchmark_id": benchmark_id,
        "name": request.name,
        "results": records,
        "summary": summarize(records)
    }


@app.get("/runs")
def runs(limit: int = 100, benchmark_id: str | None = None):
    if not 1 <= limit <= 1000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")
    return get_evaluations(limit, benchmark_id)


@app.get("/summary")
def summary(benchmark_id: str | None = None):
    records = get_evaluations(1000, benchmark_id)
    return summarize(records)

from contextlib import asynccontextmanager
from typing import Literal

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
    expected: str | None = None
    max_tokens: int = Field(default=256, ge=1, le=2048)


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
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/runs")
def runs(limit: int = 100):
    if not 1 <= limit <= 1000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")
    return get_evaluations(limit)


@app.get("/summary")
def summary():
    records = get_evaluations(1000)
    return summarize([item["score"] for item in records])

"""FastAPI service: GET /health, POST /chat (stateless)."""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from .agent import Agent
from .catalog import get_catalog
from .retrieval import Retriever

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

# Built at import: local file + BM25 only, no network -> /health is up in ~1 s
# even when OPENAI_BASE_URL is unreachable.
CATALOG = get_catalog()
AGENT = Agent(CATALOG, Retriever(CATALOG))

app = FastAPI(title="SHL Assessment Recommender")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)

    @field_validator("messages")
    @classmethod
    def last_is_user(cls, v: list[Message]) -> list[Message]:
        if v[-1].role != "user":
            raise ValueError("last message must be from the user")
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    msgs = [m.model_dump() for m in req.messages]
    try:
        out = await run_in_threadpool(AGENT.respond, msgs)
    except Exception:  # last-resort safety net: never break the schema
        log.exception("unhandled error in agent")
        out = {
            "reply": "Sorry, something went wrong. Could you rephrase what role you are hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        }
    # Hard guarantee: only catalog URLs leave the service.
    out["recommendations"] = [r for r in out["recommendations"] if CATALOG.is_valid_url(r["url"])][:10]
    return ChatResponse(**out)

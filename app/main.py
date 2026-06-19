from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, status

from app.config import get_settings
from app.db import Database
from app.runtime import LLMeshRuntime, SafeModeViolation
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    runtime = LLMeshRuntime(
        settings=settings,
        database=Database(settings.database_url),
    )
    await runtime.start()

    app.state.settings = settings
    app.state.runtime = runtime

    try:
        yield
    finally:
        await runtime.close()


app = FastAPI(
    title="LLMesh",
    description="Multi-provider LLM Agentic Router",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request_body: ChatCompletionRequest,
    request: Request,
) -> ChatCompletionResponse:
    _authorize(request)
    if request_body.stream:
        raise HTTPException(status_code=400, detail="Streaming is not implemented in this router.")
    runtime: LLMeshRuntime = request.app.state.runtime
    try:
        return await runtime.chat_completion(
            request_body,
            request_id=request.headers.get("x-request-id"),
            client_host=request.client.host if request.client else None,
        )
    except SafeModeViolation as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Provider call failed: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/v1/router/decision")
async def router_decision(request_body: ChatCompletionRequest, request: Request) -> dict[str, Any]:
    _authorize(request)
    runtime: LLMeshRuntime = request.app.state.runtime
    started = time.perf_counter()
    try:
        decision = await runtime.decide(request_body)
    except SafeModeViolation as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (RuntimeError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=f"Router Agent failed: {exc}") from exc
    return {
        "decision": decision.model_dump(),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


@app.get("/stats")
async def stats(request: Request) -> dict[str, Any]:
    _authorize(request)
    database: Database = request.app.state.runtime.database
    return {"providers": await database.stats()}


@app.get("/decision-log")
async def decision_log(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    provider: str | None = Query(default=None),
) -> dict[str, Any]:
    _authorize(request)
    database: Database = request.app.state.runtime.database
    return {"items": await database.decision_log(limit=limit, provider=provider)}


def _authorize(request: Request) -> None:
    api_key = request.app.state.settings.llmesh_api_key
    if not api_key:
        return
    expected = f"Bearer {api_key}"
    if request.headers.get("authorization") != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid LLMesh API key.",
        )

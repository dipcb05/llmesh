from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings, default_model_for_provider, load_routing_config
from app.db import Database
from app.providers.mcp_tools import invoke_provider_tool
from app.router_agent import RouterAgent, last_user_message
from app.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ProviderResult,
    RouterDecision,
)


class SafeModeViolation(RuntimeError):
    """Raised when a router decision would violate the active safe routing policy."""


@dataclass(slots=True)
class SafeRoutingPolicy:
    enabled: bool = False
    allowed_providers: tuple[str, ...] = ("ollama",)
    fallback_to_ollama: bool = True

    def apply(self, decision: RouterDecision, routing_config: dict[str, Any]) -> RouterDecision:
        if not self.enabled or decision.provider in self.allowed_providers:
            return decision
        if self.fallback_to_ollama and "ollama" in self.allowed_providers:
            return RouterDecision(
                provider="ollama",
                model=default_model_for_provider(routing_config, "ollama"),
                reason=(
                    "Safe mode redirected the request to Ollama because the Router Agent "
                    f"selected disallowed provider '{decision.provider}'. Original reason: "
                    f"{decision.reason}"
                ),
            )
        raise SafeModeViolation(
            f"Safe mode blocked provider '{decision.provider}'. "
            f"Allowed providers: {', '.join(self.allowed_providers)}"
        )


class LLMeshRuntime:
    def __init__(
        self,
        *,
        settings: Settings,
        database: Database | None = None,
        safe_policy: SafeRoutingPolicy | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.safe_policy = safe_policy or SafeRoutingPolicy()
        self.routing_yaml = ""
        self.routing_config: dict[str, Any] = {}

    async def start(self) -> None:
        self.routing_yaml, self.routing_config = load_routing_config(
            self.settings.routing_config_path
        )
        if self.database is not None:
            await self.database.connect()

    async def close(self) -> None:
        if self.database is not None:
            await self.database.close()

    async def decide(self, request_body: ChatCompletionRequest) -> RouterDecision:
        router = RouterAgent(
            settings=self.settings,
            routing_yaml=self.routing_yaml,
            routing_config=self.routing_config,
        )
        decision = await router.decide(request_body)
        return self.safe_policy.apply(decision, self.routing_config)

    async def chat_completion(
        self,
        request_body: ChatCompletionRequest,
        *,
        request_id: str | None = None,
        client_host: str | None = None,
    ) -> ChatCompletionResponse:
        if not request_body.messages:
            raise ValueError("messages must contain at least one message.")

        request_id = request_id or f"req_{uuid.uuid4().hex}"
        log_id = f"log_{uuid.uuid4().hex}"
        start = time.perf_counter()

        decision = await self.decide(request_body)
        metadata: dict[str, Any] = {
            "client_host": client_host,
            "requested_model": request_body.model,
            "user": request_body.user,
            "request_metadata": request_body.metadata,
            "safe_mode": self.safe_policy.enabled,
            "allowed_providers": list(self.safe_policy.allowed_providers),
        }

        if self.database is not None:
            await self.database.insert_decision(
                log_id=log_id,
                request_id=request_id,
                user_message=last_user_message(request_body),
                router_provider=self.settings.router_provider,
                router_model=self.settings.router_model,
                decision_provider=decision.provider,
                decision_model=decision.model,
                decision_reason=decision.reason,
                metadata=metadata,
            )

        try:
            result = await invoke_provider_tool(
                decision.provider,
                model=decision.model,
                messages=[message.model_dump() for message in request_body.messages],
                max_tokens=request_body.max_tokens,
                temperature=request_body.temperature,
            )
        except (RuntimeError, ValueError, httpx.HTTPError) as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            if self.database is not None:
                await self.database.update_completion(
                    log_id=log_id,
                    status="failed",
                    error=str(exc),
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    estimated_cost=0,
                    latency_ms=latency_ms,
                )
            raise

        latency_ms = (time.perf_counter() - start) * 1000
        await self._log_success(log_id, result, latency_ms)

        return ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=result.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=result.content),
                    finish_reason="stop",
                )
            ],
            usage=result.usage,
            router_decision=decision,
        )

    async def _log_success(
        self,
        log_id: str,
        result: ProviderResult,
        latency_ms: float,
    ) -> None:
        if self.database is None:
            return
        await self.database.update_completion(
            log_id=log_id,
            status="completed",
            error=None,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
            estimated_cost=result.estimated_cost,
            latency_ms=latency_ms,
        )

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import ValidationError

from app.config import Settings, default_model_for_provider
from app.schemas import ChatCompletionRequest, RouterDecision


def estimated_tokens_from_text(text: str) -> int:
    return max(1, round(len(text) / 4))


def last_user_message(request: ChatCompletionRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            return message.content
    return request.messages[-1].content if request.messages else ""


class RouterAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        routing_yaml: str,
        routing_config: dict[str, Any],
    ) -> None:
        self.settings = settings
        self.routing_yaml = routing_yaml
        self.routing_config = routing_config

    async def decide(self, request: ChatCompletionRequest) -> RouterDecision:
        payload = {
            "requested_model": request.model,
            "requested_max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "estimated_input_tokens": estimated_tokens_from_text(
                "\n".join(message.content for message in request.messages)
            ),
            "messages": [message.model_dump() for message in request.messages],
        }

        provider = self.settings.router_provider.lower()
        if provider == "openai":
            raw = await self._decide_with_openai(payload)
        elif provider == "anthropic":
            raw = await self._decide_with_anthropic(payload)
        elif provider == "ollama":
            raw = await self._decide_with_ollama(payload)
        else:
            raise RuntimeError("ROUTER_PROVIDER must be 'openai', 'anthropic', or 'ollama'.")

        decision = self._parse_decision(raw)
        if not decision.model:
            decision.model = default_model_for_provider(self.routing_config, decision.provider)
        return decision

    def _system_prompt(self) -> str:
        return f"""
You are the Router Agent for a multi-provider LLM gateway.

Your only job is to read the routing.yaml configuration and the incoming request metadata,
then choose exactly one downstream provider and model.

Return only strict JSON with this schema:
{{"provider":"openai|anthropic|groq|ollama","model":"model-name","reason":"brief human-readable reason"}}

Do not answer the user's request. Do not include markdown. Do not invent providers.
The Python service will log your JSON decision before invoking the selected MCP tool.

routing.yaml:
```yaml
{self.routing_yaml}
```
""".strip()

    async def _decide_with_openai(self, payload: dict[str, Any]) -> str:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when ROUTER_PROVIDER=openai.")

        body = {
            "model": self.settings.router_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True)},
            ],
        }
        async with httpx.AsyncClient(timeout=self.settings.router_timeout_seconds) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json=body,
            )
            response.raise_for_status()
            raw = response.json()
        return raw["choices"][0]["message"]["content"] or ""

    async def _decide_with_anthropic(self, payload: dict[str, Any]) -> str:
        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required when ROUTER_PROVIDER=anthropic.")

        body = {
            "model": self.settings.router_model,
            "temperature": 0,
            "max_tokens": 512,
            "system": self._system_prompt(),
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=True),
                }
            ],
        }
        async with httpx.AsyncClient(timeout=self.settings.router_timeout_seconds) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.settings.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
            )
            response.raise_for_status()
            raw = response.json()

        parts = raw.get("content") or []
        return "".join(part.get("text", "") for part in parts if part.get("type") == "text")

    async def _decide_with_ollama(self, payload: dict[str, Any]) -> str:
        body = {
            "model": self.settings.router_model,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True)},
            ],
            "stream": False,
            "format": "json",
        }
        async with httpx.AsyncClient(timeout=self.settings.router_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json=body,
            )
            response.raise_for_status()
            raw = response.json()
        return (raw.get("message") or {}).get("content") or ""

    def _parse_decision(self, raw: str) -> RouterDecision:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise RuntimeError(f"Router Agent did not return JSON: {raw}") from None
            parsed = json.loads(raw[start : end + 1])

        try:
            return RouterDecision.model_validate(parsed)
        except ValidationError as exc:
            raise RuntimeError(f"Router Agent returned an invalid decision: {parsed}") from exc

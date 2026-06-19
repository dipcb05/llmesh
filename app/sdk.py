from __future__ import annotations

import asyncio
from collections.abc import Sequence

import httpx

from app.config import Settings
from app.runtime import LLMeshRuntime, SafeRoutingPolicy
from app.schemas import ChatCompletionRequest, ChatCompletionResponse, ChatMessage, RouterDecision


class LLMesh:
    """Embedded Python interface for using LLMesh as a library object."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        safe: bool = False,
        allowed_providers: Sequence[str] = ("ollama",),
    ) -> None:
        self.settings = settings or Settings()
        self.runtime = LLMeshRuntime(
            settings=self.settings,
            safe_policy=SafeRoutingPolicy(
                enabled=safe,
                allowed_providers=tuple(allowed_providers),
            ),
        )
        self._started = False

    async def __aenter__(self) -> LLMesh:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def start(self) -> None:
        if not self._started:
            await self.runtime.start()
            self._started = True

    async def close(self) -> None:
        await self.runtime.close()
        self._started = False

    async def decide(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[ChatMessage | dict[str, str]] | None = None,
        max_tokens: int | None = None,
    ) -> RouterDecision:
        await self.start()
        request = self._request(prompt, messages=messages, max_tokens=max_tokens)
        return await self.runtime.decide(request)

    async def chat(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[ChatMessage | dict[str, str]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatCompletionResponse:
        await self.start()
        request = self._request(
            prompt,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return await self.runtime.chat_completion(request)

    def chat_sync(self, prompt: str, *, max_tokens: int | None = None) -> ChatCompletionResponse:
        return asyncio.run(self.chat(prompt, max_tokens=max_tokens))

    def _request(
        self,
        prompt: str | None,
        *,
        messages: Sequence[ChatMessage | dict[str, str]] | None,
        max_tokens: int | None,
        temperature: float | None = None,
    ) -> ChatCompletionRequest:
        if messages is None:
            if prompt is None:
                raise ValueError("Provide either prompt or messages.")
            normalized = [ChatMessage(role="user", content=prompt)]
        else:
            normalized = [
                message if isinstance(message, ChatMessage) else ChatMessage.model_validate(message)
                for message in messages
            ]

        return ChatCompletionRequest(
            model="auto",
            messages=normalized,
            max_tokens=max_tokens,
            temperature=temperature,
        )


class LLMeshClient:
    """HTTP client for using a running LLMesh service from another app."""

    def __init__(self, base_url: str = "http://localhost:8000", api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    async def chat(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    async def decide(self, prompt: str, *, max_tokens: int | None = None) -> dict:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/router/decision",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()

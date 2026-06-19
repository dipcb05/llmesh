from __future__ import annotations

from typing import Any

import httpx

from app.config import estimate_cost
from app.schemas import ChatMessage, ProviderResult, TokenUsage


def _messages_payload(messages: list[ChatMessage] | list[dict[str, str]]) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, ChatMessage):
            payload.append({"role": message.role, "content": message.content})
        else:
            payload.append({"role": message["role"], "content": message["content"]})
    return payload


def _openai_like_usage(raw: dict[str, Any]) -> TokenUsage:
    usage = raw.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


async def openai_chat(
    *,
    api_key: str | None,
    model: str,
    messages: list[ChatMessage] | list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    timeout: float,
    routing_config: dict[str, Any],
) -> ProviderResult:
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for openai_complete.")

    body: dict[str, Any] = {
        "model": model,
        "messages": _messages_payload(messages),
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
        )
        response.raise_for_status()
        raw = response.json()

    content = raw["choices"][0]["message"]["content"] or ""
    usage = _openai_like_usage(raw)
    return ProviderResult(
        provider="openai",
        model=model,
        content=content,
        usage=usage,
        estimated_cost=estimate_cost(
            routing_config,
            "openai",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
        ),
        raw=raw,
    )


async def groq_chat(
    *,
    api_key: str | None,
    model: str,
    messages: list[ChatMessage] | list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    timeout: float,
    routing_config: dict[str, Any],
) -> ProviderResult:
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required for groq_complete.")

    body: dict[str, Any] = {
        "model": model,
        "messages": _messages_payload(messages),
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
        )
        response.raise_for_status()
        raw = response.json()

    content = raw["choices"][0]["message"]["content"] or ""
    usage = _openai_like_usage(raw)
    return ProviderResult(
        provider="groq",
        model=model,
        content=content,
        usage=usage,
        estimated_cost=estimate_cost(
            routing_config,
            "groq",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
        ),
        raw=raw,
    )


async def anthropic_chat(
    *,
    api_key: str | None,
    model: str,
    messages: list[ChatMessage] | list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    timeout: float,
    routing_config: dict[str, Any],
) -> ProviderResult:
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for anthropic_complete.")

    system_parts: list[str] = []
    anthropic_messages: list[dict[str, str]] = []
    for message in _messages_payload(messages):
        if message["role"] == "system":
            system_parts.append(message["content"])
        elif message["role"] in {"user", "assistant"}:
            anthropic_messages.append(message)

    body: dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": max_tokens or 1024,
    }
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    if temperature is not None:
        body["temperature"] = temperature

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
        )
        response.raise_for_status()
        raw = response.json()

    content_parts = raw.get("content") or []
    content = "".join(part.get("text", "") for part in content_parts if part.get("type") == "text")
    raw_usage = raw.get("usage") or {}
    usage = TokenUsage(
        prompt_tokens=int(raw_usage.get("input_tokens") or 0),
        completion_tokens=int(raw_usage.get("output_tokens") or 0),
    )
    usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
    return ProviderResult(
        provider="anthropic",
        model=model,
        content=content,
        usage=usage,
        estimated_cost=estimate_cost(
            routing_config,
            "anthropic",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
        ),
        raw=raw,
    )


async def ollama_chat(
    *,
    base_url: str,
    model: str,
    messages: list[ChatMessage] | list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    timeout: float,
    routing_config: dict[str, Any],
) -> ProviderResult:
    options: dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = temperature
    if max_tokens is not None:
        options["num_predict"] = max_tokens

    body: dict[str, Any] = {
        "model": model,
        "messages": _messages_payload(messages),
        "stream": False,
    }
    if options:
        body["options"] = options

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{base_url.rstrip('/')}/api/chat", json=body)
        response.raise_for_status()
        raw = response.json()

    content = (raw.get("message") or {}).get("content") or ""
    usage = TokenUsage(
        prompt_tokens=int(raw.get("prompt_eval_count") or 0),
        completion_tokens=int(raw.get("eval_count") or 0),
    )
    usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
    return ProviderResult(
        provider="ollama",
        model=model,
        content=content,
        usage=usage,
        estimated_cost=estimate_cost(
            routing_config,
            "ollama",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
        ),
        raw=raw,
    )

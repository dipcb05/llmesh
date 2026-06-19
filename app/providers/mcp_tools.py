from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from app.config import get_settings, load_routing_config
from app.providers.http_clients import anthropic_chat, groq_chat, ollama_chat, openai_chat
from app.schemas import ProviderResult


mcp = FastMCP("llmesh-provider-tools")

def _runtime_config() -> tuple[Any, dict[str, Any]]:
    settings = get_settings()
    _, routing_config = load_routing_config(settings.routing_config_path)
    return settings, routing_config


@mcp.tool
async def openai_complete(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Complete a chat request with OpenAI's Chat Completions API."""
    return await _openai_complete_impl(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )


async def _openai_complete_impl(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    settings, routing_config = _runtime_config()
    result = await openai_chat(
        api_key=settings.openai_api_key,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.provider_timeout_seconds,
        routing_config=routing_config,
    )
    return result.model_dump()


@mcp.tool
async def anthropic_complete(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Complete a chat request with Anthropic's Messages API."""
    return await _anthropic_complete_impl(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )


async def _anthropic_complete_impl(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    settings, routing_config = _runtime_config()
    result = await anthropic_chat(
        api_key=settings.anthropic_api_key,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.provider_timeout_seconds,
        routing_config=routing_config,
    )
    return result.model_dump()


@mcp.tool
async def groq_complete(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Complete a chat request with Groq's OpenAI-compatible API."""
    return await _groq_complete_impl(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )


async def _groq_complete_impl(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    settings, routing_config = _runtime_config()
    result = await groq_chat(
        api_key=settings.groq_api_key,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.provider_timeout_seconds,
        routing_config=routing_config,
    )
    return result.model_dump()


@mcp.tool
async def ollama_complete(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Complete a chat request with a local Ollama server."""
    return await _ollama_complete_impl(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )


async def _ollama_complete_impl(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    settings, routing_config = _runtime_config()
    result = await ollama_chat(
        base_url=settings.ollama_base_url,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.provider_timeout_seconds,
        routing_config=routing_config,
    )
    return result.model_dump()


async def invoke_provider_tool(
    provider: str,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None,
    temperature: float | None,
) -> ProviderResult:
    tool_registry = {
        "openai": _openai_complete_impl,
        "anthropic": _anthropic_complete_impl,
        "groq": _groq_complete_impl,
        "ollama": _ollama_complete_impl,
    }
    if provider not in tool_registry:
        raise ValueError(f"Unsupported provider: {provider}")

    raw_result = await tool_registry[provider](
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return ProviderResult.model_validate(raw_result)


if __name__ == "__main__":
    mcp.run()

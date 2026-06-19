from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ProviderName = Literal["openai", "anthropic", "groq", "ollama"]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] | str
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default="auto", description="Use auto to let the Router Agent choose.")
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    user: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouterDecision(BaseModel):
    provider: ProviderName
    model: str
    reason: str


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ProviderResult(BaseModel):
    provider: ProviderName
    model: str
    content: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: TokenUsage
    router_decision: RouterDecision


class DecisionLogEntry(BaseModel):
    id: str
    created_at: str
    request_id: str
    user_message: str
    router_provider: str
    router_model: str
    decision_provider: str
    decision_model: str
    decision_reason: str
    status: str
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost: float
    latency_ms: float
    metadata: dict[str, Any]

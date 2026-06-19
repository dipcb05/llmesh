from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://llmesh:llmesh@localhost:5432/llmesh"
    routing_config_path: str = "routing.yaml"

    router_provider: str = "openai"
    router_model: str = "gpt-4o-mini"

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    provider_timeout_seconds: float = 90.0
    router_timeout_seconds: float = 30.0
    llmesh_api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_routing_config(path: str | Path) -> tuple[str, dict[str, Any]]:
    config_path = resolve_config_path(path)
    raw = config_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw) or {}
    if not isinstance(parsed, dict):
        raise ValueError("routing.yaml must contain a YAML mapping at the top level.")
    return raw, parsed


def resolve_config_path(path: str | Path) -> Path:
    config_path = Path(path)
    if config_path.exists():
        return config_path

    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        bundled = Path(bundle_dir) / config_path.name
        if bundled.exists():
            return bundled

    return config_path


def default_model_for_provider(config: dict[str, Any], provider: str) -> str:
    provider_config = (config.get("models") or {}).get(provider) or {}
    default = provider_config.get("default")
    if not default:
        raise ValueError(f"routing.yaml must define models.{provider}.default")
    return str(default)


def estimate_cost(
    config: dict[str, Any],
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    pricing = ((config.get("pricing") or {}).get(provider) or {}).get(model) or {}
    input_per_1m = float(pricing.get("input_per_1m") or 0)
    output_per_1m = float(pricing.get("output_per_1m") or 0)
    return round(
        (prompt_tokens / 1_000_000 * input_per_1m)
        + (completion_tokens / 1_000_000 * output_per_1m),
        8,
    )

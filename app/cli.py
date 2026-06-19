from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence

import uvicorn

from app.config import Settings
from app.runtime import SafeModeViolation
from app.sdk import LLMesh


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="llmesh",
        description="LLMesh multi-provider LLM router service and SDK runner.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    serve = subcommands.add_parser("serve", help="Run LLMesh as an HTTP service.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    chat = subcommands.add_parser("chat", help="Send one prompt through the router.")
    chat.add_argument("prompt")
    chat.add_argument("--max-tokens", type=int, default=500)
    chat.add_argument("--safe", action="store_true", help="Allow only local/safe providers.")
    chat.add_argument("--allowed-provider", action="append", default=["ollama"])

    decide = subcommands.add_parser("decide", help="Return only the router decision.")
    decide.add_argument("prompt")
    decide.add_argument("--max-tokens", type=int, default=500)
    decide.add_argument("--safe", action="store_true")
    decide.add_argument("--allowed-provider", action="append", default=["ollama"])

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)
        return

    if args.command == "chat":
        result = asyncio.run(
            _chat(
                args.prompt,
                max_tokens=args.max_tokens,
                safe=args.safe,
                allowed_providers=args.allowed_provider,
            )
        )
        print(result)
        return

    if args.command == "decide":
        result = asyncio.run(
            _decide(
                args.prompt,
                max_tokens=args.max_tokens,
                safe=args.safe,
                allowed_providers=args.allowed_provider,
            )
        )
        print(result)


async def _chat(
    prompt: str,
    *,
    max_tokens: int,
    safe: bool,
    allowed_providers: Sequence[str],
) -> str:
    try:
        async with LLMesh(
            settings=Settings(),
            safe=safe,
            allowed_providers=tuple(allowed_providers),
        ) as mesh:
            response = await mesh.chat(prompt, max_tokens=max_tokens)
    except SafeModeViolation as exc:
        return f"Safe mode blocked request: {exc}"
    return response.choices[0].message.content


async def _decide(
    prompt: str,
    *,
    max_tokens: int,
    safe: bool,
    allowed_providers: Sequence[str],
) -> str:
    try:
        async with LLMesh(
            settings=Settings(),
            safe=safe,
            allowed_providers=tuple(allowed_providers),
        ) as mesh:
            decision = await mesh.decide(prompt, max_tokens=max_tokens)
    except SafeModeViolation as exc:
        return json.dumps({"blocked": True, "reason": str(exc)}, indent=2)
    return json.dumps(decision.model_dump(), indent=2)


if __name__ == "__main__":
    main()

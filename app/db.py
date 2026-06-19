from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

import asyncpg


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS decision_logs (
    id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    request_id TEXT NOT NULL,
    user_message TEXT NOT NULL,
    router_provider TEXT NOT NULL,
    router_model TEXT NOT NULL,
    decision_provider TEXT NOT NULL,
    decision_model TEXT NOT NULL,
    decision_reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'decided',
    error TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost NUMERIC NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS decision_logs_created_at_idx
    ON decision_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS decision_logs_provider_idx
    ON decision_logs (decision_provider);
"""


class Database:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self.pool = await asyncpg.create_pool(self.database_url)
        async with self.pool.acquire() as conn:
            await conn.execute(CREATE_TABLE_SQL)

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    def _pool(self) -> asyncpg.Pool:
        if self.pool is None:
            raise RuntimeError("Database pool is not initialized.")
        return self.pool

    async def insert_decision(
        self,
        *,
        log_id: str,
        request_id: str,
        user_message: str,
        router_provider: str,
        router_model: str,
        decision_provider: str,
        decision_model: str,
        decision_reason: str,
        metadata: Mapping[str, Any],
    ) -> None:
        async with self._pool().acquire() as conn:
            await conn.execute(
                """
                INSERT INTO decision_logs (
                    id, request_id, user_message, router_provider, router_model,
                    decision_provider, decision_model, decision_reason, metadata
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb)
                """,
                log_id,
                request_id,
                user_message,
                router_provider,
                router_model,
                decision_provider,
                decision_model,
                decision_reason,
                json.dumps(dict(metadata)),
            )

    async def update_completion(
        self,
        *,
        log_id: str,
        status: str,
        error: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        estimated_cost: float,
        latency_ms: float,
    ) -> None:
        async with self._pool().acquire() as conn:
            await conn.execute(
                """
                UPDATE decision_logs
                SET status = $2,
                    error = $3,
                    prompt_tokens = $4,
                    completion_tokens = $5,
                    total_tokens = $6,
                    estimated_cost = $7,
                    latency_ms = $8
                WHERE id = $1
                """,
                log_id,
                status,
                error,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                estimated_cost,
                latency_ms,
            )

    async def stats(self) -> list[dict[str, Any]]:
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    decision_provider AS provider,
                    COUNT(*)::int AS requests,
                    COALESCE(SUM(prompt_tokens), 0)::int AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0)::int AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0)::int AS total_tokens,
                    COALESCE(SUM(estimated_cost), 0)::float AS estimated_cost,
                    COALESCE(AVG(latency_ms), 0)::float AS avg_latency_ms
                FROM decision_logs
                GROUP BY decision_provider
                ORDER BY requests DESC, provider ASC
                """
            )
            return [dict(row) for row in rows]

    async def decision_log(self, limit: int, provider: str | None) -> list[dict[str, Any]]:
        query = """
            SELECT
                id,
                created_at::text AS created_at,
                request_id,
                user_message,
                router_provider,
                router_model,
                decision_provider,
                decision_model,
                decision_reason,
                status,
                error,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                estimated_cost::float AS estimated_cost,
                latency_ms,
                metadata
            FROM decision_logs
        """
        args: list[Any] = []
        if provider:
            query += " WHERE decision_provider = $1"
            args.append(provider)
        query += f" ORDER BY created_at DESC LIMIT ${len(args) + 1}"
        args.append(limit)

        async with self._pool().acquire() as conn:
            rows = await conn.fetch(query, *args)
            return [dict(row) for row in rows]

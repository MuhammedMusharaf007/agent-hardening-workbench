"""Unit tests for ResilientExecutor async timeouts and transient retries."""

from __future__ import annotations

import asyncio

import pytest

from agent_workbench.hardening.resilience import ResilientExecutor
from agent_workbench.models import ModelTier
from agent_workbench.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)


class _FlakyProvider(BaseLLMProvider):
    def __init__(self, failures: list[Exception], sleep_seconds: float = 0.0) -> None:
        self._failures = list(failures)
        self._sleep_seconds = sleep_seconds
        self.calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self._sleep_seconds > 0:
            await asyncio.sleep(self._sleep_seconds)
        if self._failures:
            raise self._failures.pop(0)
        return LLMResponse(
            content='{"ok": true}',
            model_id=request.model_id,
            model_tier=request.model_tier,
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=10.0,
            cost_usd=0.001,
        )


def _req() -> LLMRequest:
    return LLMRequest(
        ticket_id="T-RETRY",
        system_prompt="Sys",
        user_prompt="User",
        model_tier=ModelTier.TIER1_FAST,
        model_id="fast-test",
    )


async def test_resilience_recovers_from_429_and_503() -> None:
    provider = _FlakyProvider(
        [ProviderRateLimitError("429"), ProviderServerError("503")]
    )
    executor = ResilientExecutor(
        provider=provider,
        timeout_seconds=1.0,
        max_attempts=3,
        backoff_base_seconds=0.005,
        backoff_max_seconds=0.02,
    )
    result = await executor.execute(_req())
    assert result.attempts == 3
    assert result.retries == 2
    assert len(result.retry_stages) == 2
    assert provider.calls == 3


async def test_resilience_converts_slow_call_to_timeout_error() -> None:
    provider = _FlakyProvider([], sleep_seconds=0.2)
    executor = ResilientExecutor(
        provider=provider,
        timeout_seconds=0.03,
        max_attempts=2,
        backoff_base_seconds=0.005,
        backoff_max_seconds=0.01,
    )
    with pytest.raises(ProviderTimeoutError):
        await executor.execute(_req())
    assert provider.calls == 2

"""Unit tests for ReplayLLMProvider and LiveLLMProvider adapters."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from agent_workbench.config import Settings
from agent_workbench.models import AccountTier, ModelTier, SupportTicket
from agent_workbench.providers.base import (
    LLMRequest,
    ProviderError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from agent_workbench.providers.live_provider import LiveLLMProvider
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.providers.replay_provider import ReplayLLMProvider


def _sample_ticket(ticket_id: str = "SIMPLE-01") -> SupportTicket:
    return SupportTicket(
        ticket_id=ticket_id,
        account_id="acct_1",
        account_tier=AccountTier.STARTER,
        subject="Password reset",
        body="How do I reset my password?",
        monthly_plan_usd=49.0,
        intent_namespace="auth_faq",
    )


async def test_replay_provider_is_deterministic() -> None:
    settings = Settings()
    provider = ReplayLLMProvider(settings, PricingCalculator.from_settings(settings))
    req = LLMRequest(
        ticket_id="SIMPLE-01",
        system_prompt="System prompt",
        user_prompt="How do I reset my password?",
        model_tier=ModelTier.TIER2_FRONTIER,
        model_id=settings.tier2_model,
        ticket_context=_sample_ticket(),
    )
    r1 = await provider.generate(req)
    r2 = await provider.generate(req)
    assert r1 == r2
    assert r1.cost_usd > 0.0


async def test_replay_provider_transient_429_recovers_on_retry() -> None:
    settings = Settings()
    provider = ReplayLLMProvider(settings, PricingCalculator.from_settings(settings))
    req_attempt_1 = LLMRequest(
        ticket_id="COMP-05",
        system_prompt="System",
        user_prompt="Outage credit",
        model_tier=ModelTier.TIER2_FRONTIER,
        model_id=settings.tier2_model,
        attempt=1,
        ticket_context=_sample_ticket("COMP-05"),
    )
    with pytest.raises(ProviderRateLimitError):
        await provider.generate(req_attempt_1)

    req_attempt_2 = req_attempt_1.model_copy(update={"attempt": 2})
    resp = await provider.generate(req_attempt_2)
    assert resp.content


async def test_live_provider_openai_compatible_adapter() -> None:
    secret = "sk-test-secret-do-not-leak"
    settings = Settings(
        llm_api_base_url="https://api.example.com/v1",
        llm_api_key=SecretStr(secret),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret}"
        assert str(request.url) == "https://api.example.com/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = LiveLLMProvider(
            settings, PricingCalculator.from_settings(settings), client=client
        )
        resp = await provider.generate(
            LLMRequest(
                ticket_id="T-1",
                system_prompt="Sys",
                user_prompt="User",
                model_tier=ModelTier.TIER1_FAST,
                model_id="fast-model",
            )
        )
    assert json.loads(resp.content) == {"ok": True}
    assert resp.prompt_tokens == 1000
    assert resp.completion_tokens == 200
    assert resp.cost_usd > 0.0


async def test_live_provider_gemini_adapter() -> None:
    secret = "AIza-fake-key-xyz"
    settings = Settings(
        llm_api_base_url="https://generativelanguage.googleapis.com/v1beta",
        llm_api_key=SecretStr(secret),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == secret
        assert str(request.url).endswith("/models/gemini-2.5-flash-lite:generateContent")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 120},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = LiveLLMProvider(
            settings, PricingCalculator.from_settings(settings), client=client
        )
        resp = await provider.generate(
            LLMRequest(
                ticket_id="T-2",
                system_prompt="Sys",
                user_prompt="User",
                model_tier=ModelTier.TIER1_FAST,
                model_id="gemini-2.5-flash-lite",
            )
        )
    assert resp.prompt_tokens == 800
    assert resp.completion_tokens == 120


async def test_live_provider_maps_errors_and_redacts_secret() -> None:
    secret = "sk-super-secret-value"
    settings = Settings(
        llm_api_base_url="https://api.example.com/v1",
        llm_api_key=SecretStr(secret),
    )

    for status, exc_cls in [
        (429, ProviderRateLimitError),
        (503, ProviderServerError),
    ]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r, s=status: httpx.Response(s, text="err"))
        ) as client:
            provider = LiveLLMProvider(
                settings, PricingCalculator.from_settings(settings), client=client
            )
            with pytest.raises(exc_cls):
                await provider.generate(
                    LLMRequest(
                        ticket_id="T-ERR",
                        system_prompt="Sys",
                        user_prompt="User",
                        model_tier=ModelTier.TIER1_FAST,
                        model_id="fast-model",
                    )
                )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(401, text=f"Invalid key {secret}")
        )
    ) as client:
        provider = LiveLLMProvider(
            settings, PricingCalculator.from_settings(settings), client=client
        )
        with pytest.raises(ProviderError) as exc_info:
            await provider.generate(
                LLMRequest(
                    ticket_id="T-401",
                    system_prompt="Sys",
                    user_prompt="User",
                    model_tier=ModelTier.TIER1_FAST,
                    model_id="fast-model",
                )
            )
        assert secret not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)

    def timeout_handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        provider = LiveLLMProvider(
            settings, PricingCalculator.from_settings(settings), client=client
        )
        with pytest.raises(ProviderTimeoutError):
            await provider.generate(
                LLMRequest(
                    ticket_id="T-TO",
                    system_prompt="Sys",
                    user_prompt="User",
                    model_tier=ModelTier.TIER1_FAST,
                    model_id="fast-model",
                )
            )

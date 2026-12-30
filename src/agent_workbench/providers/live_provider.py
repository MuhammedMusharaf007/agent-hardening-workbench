"""Live httpx LLM provider supporting OpenAI-compatible and Gemini REST APIs."""

from __future__ import annotations

import time
from typing import Any

import httpx

from agent_workbench.config import Settings
from agent_workbench.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from agent_workbench.providers.pricing import PricingCalculator


class LiveLLMProvider(BaseLLMProvider):
    """Async REST adapter for live OpenAI-compatible or Gemini API endpoints."""

    def __init__(
        self,
        settings: Settings,
        pricing: PricingCalculator,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._pricing = pricing
        self._client = client

    def _get_api_key(self) -> str:
        if not self._settings.llm_api_key:
            raise ProviderError("LLM_API_KEY is required when PIPELINE_MODE=live.")
        key = self._settings.llm_api_key.get_secret_value().strip()
        if not key:
            raise ProviderError("LLM_API_KEY is empty; configure a valid secret for live mode.")
        return key

    def _get_base_url(self) -> str:
        base_url = self._settings.llm_api_base_url.strip().rstrip("/")
        if not base_url:
            raise ProviderError("LLM_API_BASE_URL is required when PIPELINE_MODE=live.")
        return base_url

    @staticmethod
    def _redact(text: str, secret: str) -> str:
        if secret and secret in text:
            return text.replace(secret, "[REDACTED]")
        return text

    async def generate(self, request: LLMRequest) -> LLMResponse:
        api_key = self._get_api_key()
        base_url = self._get_base_url()
        is_gemini = "generativelanguage.googleapis.com" in base_url.lower()

        if is_gemini:
            url = f"{base_url}/models/{request.model_id}:generateContent"
            headers = {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": request.system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
                "generationConfig": {
                    "temperature": request.temperature,
                    "maxOutputTokens": request.max_tokens,
                    "responseMimeType": "application/json",
                },
            }
        else:
            url = f"{base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": request.model_id,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": request.user_prompt},
                ],
            }

        start = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(url, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(
                    timeout=self._settings.provider_timeout_seconds
                ) as temp_client:
                    resp = await temp_client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Provider request timed out after {self._settings.provider_timeout_seconds}s"
            ) from exc
        except httpx.HTTPError as exc:
            msg = self._redact(str(exc), api_key)
            raise ProviderError(f"HTTP transport error: {msg}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code == 429:
            raise ProviderRateLimitError("HTTP 429: Upstream provider rate limit exceeded")
        if resp.status_code >= 500:
            raise ProviderServerError(f"HTTP {resp.status_code}: Upstream provider server error")
        if resp.status_code >= 400:
            safe_body = self._redact(resp.text[:300], api_key)
            raise ProviderError(f"HTTP {resp.status_code}: {safe_body}")

        try:
            data = resp.json()
            if is_gemini:
                content = data["candidates"][0]["content"]["parts"][0]["text"]
                usage = data.get("usageMetadata", {})
                prompt_tokens = int(usage.get("promptTokenCount", 0))
                completion_tokens = int(usage.get("candidatesTokenCount", 0))
            else:
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(
                f"Unexpected provider response payload: {type(exc).__name__}"
            ) from exc

        cost_usd = self._pricing.calculate_cost(
            request.model_tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return LLMResponse(
            content=content,
            model_id=request.model_id,
            model_tier=request.model_tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

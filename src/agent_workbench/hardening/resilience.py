"""Async timeout isolation and exponential backoff retry wrapper for LLM providers."""

from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agent_workbench.hardening.guardrails import sanitize_error_message
from agent_workbench.models import StageMetric
from agent_workbench.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)


class ExecutionAttemptResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: LLMResponse
    attempts: int = Field(ge=1)
    retries: int = Field(ge=0)
    retry_stages: list[StageMetric] = Field(default_factory=list)


class ResilientExecutor:
    """Executes LLM calls with per-call async timeouts and tenacity backoff retries."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        timeout_seconds: float = 5.0,
        max_attempts: int = 3,
        backoff_base_seconds: float = 0.05,
        backoff_max_seconds: float = 0.5,
    ) -> None:
        self._provider = provider
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds

    async def execute(self, request: LLMRequest) -> ExecutionAttemptResult:
        attempt_counter = 0
        retry_stages: list[StageMetric] = []
        tier_label = request.model_tier.value

        retrying = AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential(
                multiplier=self._backoff_base,
                min=self._backoff_base,
                max=self._backoff_max,
            ),
            retry=retry_if_exception_type(
                (ProviderRateLimitError, ProviderServerError, ProviderTimeoutError)
            ),
        )

        async for attempt in retrying:
            with attempt:
                attempt_counter += 1
                attempt_req = request.model_copy(update={"attempt": attempt_counter})
                start = time.perf_counter()
                try:
                    response = await asyncio.wait_for(
                        self._provider.generate(attempt_req),
                        timeout=self._timeout_seconds,
                    )
                    return ExecutionAttemptResult(
                        response=response,
                        attempts=attempt_counter,
                        retries=attempt_counter - 1,
                        retry_stages=retry_stages,
                    )
                except TimeoutError as exc:
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    err = ProviderTimeoutError(
                        f"Timed out after {self._timeout_seconds:.2f}s"
                    )
                    retry_stages.append(
                        StageMetric(
                            stage=f"{tier_label}_retry",
                            status="retry",
                            latency_ms=elapsed_ms,
                            cost_usd=0.0,
                            detail=sanitize_error_message(
                                f"attempt={attempt_counter} {type(err).__name__}: {err}"
                            ),
                        )
                    )
                    raise err from exc
                except (ProviderRateLimitError, ProviderServerError, ProviderTimeoutError) as exc:
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    retry_stages.append(
                        StageMetric(
                            stage=f"{tier_label}_retry",
                            status="retry",
                            latency_ms=elapsed_ms,
                            cost_usd=0.0,
                            detail=sanitize_error_message(
                                f"attempt={attempt_counter} {type(exc).__name__}: {exc}"
                            ),
                        )
                    )
                    raise

        raise RuntimeError("ResilientExecutor exited retry loop unexpectedly.")

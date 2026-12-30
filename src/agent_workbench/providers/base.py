"""Abstract base provider interface and typed LLM request/response models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from agent_workbench.models import ModelTier, SupportTicket


class ProviderError(RuntimeError):
    """Base error raised by LLM providers."""


class ProviderRateLimitError(ProviderError):
    """Raised when the upstream provider responds with HTTP 429."""


class ProviderServerError(ProviderError):
    """Raised when the upstream provider responds with HTTP 5xx."""


class ProviderTimeoutError(ProviderError):
    """Raised when an upstream provider call exceeds the configured timeout."""


class LLMRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1)
    system_prompt: str
    user_prompt: str
    model_tier: ModelTier
    model_id: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    attempt: int = Field(default=1, ge=1)
    repair_mode: bool = False
    ticket_context: SupportTicket | None = None


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    model_id: str
    model_tier: ModelTier
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)


class BaseLLMProvider(ABC):
    """Interface implemented by both replay and live LLM providers."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a single LLM generation call and return structured usage metrics."""

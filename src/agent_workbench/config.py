"""Typed environment-backed settings for the hardening workbench."""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent_workbench.models import PipelineMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pipeline_mode: PipelineMode = PipelineMode.REPLAY
    policy_version: str = "2026.12"
    cache_similarity_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    escalation_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    max_request_cost_usd: float = Field(default=0.05, gt=0.0)
    provider_timeout_seconds: float = Field(default=5.0, gt=0.0)
    llm_api_base_url: str = ""
    llm_api_key: SecretStr | None = None
    tier1_model: str = "gemini-2.5-flash-lite"
    tier2_model: str = "gemini-2.5-pro"

    tier1_input_per_1m: float = Field(default=0.15, ge=0.0)
    tier1_output_per_1m: float = Field(default=0.60, ge=0.0)
    tier2_input_per_1m: float = Field(default=3.00, ge=0.0)
    tier2_output_per_1m: float = Field(default=15.00, ge=0.0)


def get_settings() -> Settings:
    """Load settings from environment variables and optional .env file."""
    return Settings()

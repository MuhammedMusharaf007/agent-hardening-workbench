"""Transparent token pricing calculator for Tier 0, Tier 1, and Tier 2."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_workbench.config import Settings
from agent_workbench.models import ModelTier


class ModelPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)


class PricingCalculator:
    """Calculates USD token cost across model tiers using configurable rates."""

    def __init__(self, pricing_by_tier: dict[ModelTier, ModelPricing] | None = None) -> None:
        self._pricing: dict[ModelTier, ModelPricing] = pricing_by_tier or {
            ModelTier.TIER0_CACHE: ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
            ModelTier.GUARDRAIL_PRE: ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
            ModelTier.CIRCUIT_BREAKER: ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
            ModelTier.TIER1_FAST: ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
            ModelTier.TIER2_FRONTIER: ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
        }

    @classmethod
    def from_settings(cls, settings: Settings) -> PricingCalculator:
        return cls(
            pricing_by_tier={
                ModelTier.TIER0_CACHE: ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                ModelTier.GUARDRAIL_PRE: ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                ModelTier.CIRCUIT_BREAKER: ModelPricing(
                    input_per_1m_usd=0.0, output_per_1m_usd=0.0
                ),
                ModelTier.TIER1_FAST: ModelPricing(
                    input_per_1m_usd=settings.tier1_input_per_1m,
                    output_per_1m_usd=settings.tier1_output_per_1m,
                ),
                ModelTier.TIER2_FRONTIER: ModelPricing(
                    input_per_1m_usd=settings.tier2_input_per_1m,
                    output_per_1m_usd=settings.tier2_output_per_1m,
                ),
            }
        )

    def get_pricing(self, tier: ModelTier) -> ModelPricing:
        return self._pricing[tier]

    def calculate_cost(
        self,
        tier: ModelTier,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        pricing = self._pricing[tier]
        input_cost = (prompt_tokens / 1_000_000.0) * pricing.input_per_1m_usd
        output_cost = (completion_tokens / 1_000_000.0) * pricing.output_per_1m_usd
        return round(input_cost + output_cost, 8)

    @staticmethod
    def cost_per_1k_requests(total_cost_usd: float, num_requests: int) -> float:
        if num_requests <= 0:
            return 0.0
        return round((total_cost_usd / num_requests) * 1000.0, 4)

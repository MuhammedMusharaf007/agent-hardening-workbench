"""Unit tests for token pricing math and configurable rates."""

from __future__ import annotations

import pytest

from agent_workbench.config import Settings
from agent_workbench.models import ModelTier
from agent_workbench.providers.pricing import PricingCalculator


def test_default_pricing_tiers() -> None:
    calc = PricingCalculator()
    assert calc.calculate_cost(ModelTier.TIER0_CACHE, 1000, 500) == 0.0
    assert calc.calculate_cost(ModelTier.GUARDRAIL_PRE, 500, 0) == 0.0

    # Tier-1: $0.15 / 1M input, $0.60 / 1M output
    t1_cost = calc.calculate_cost(ModelTier.TIER1_FAST, 1_000_000, 1_000_000)
    assert t1_cost == pytest.approx(0.75)

    # Tier-2: $3.00 / 1M input, $15.00 / 1M output
    t2_cost = calc.calculate_cost(ModelTier.TIER2_FRONTIER, 1_000_000, 1_000_000)
    assert t2_cost == pytest.approx(18.0)


def test_custom_settings_pricing_override() -> None:
    settings = Settings(
        tier1_input_per_1m=0.20,
        tier1_output_per_1m=0.80,
        tier2_input_per_1m=5.00,
        tier2_output_per_1m=20.00,
    )
    calc = PricingCalculator.from_settings(settings)
    assert calc.calculate_cost(ModelTier.TIER1_FAST, 500_000, 250_000) == pytest.approx(0.30)
    assert calc.calculate_cost(ModelTier.TIER2_FRONTIER, 200_000, 100_000) == pytest.approx(3.00)


def test_cost_per_1k_requests() -> None:
    assert PricingCalculator.cost_per_1k_requests(0.40, 40) == pytest.approx(10.0)
    assert PricingCalculator.cost_per_1k_requests(0.40, 0) == 0.0


def test_negative_tokens_rejected() -> None:
    calc = PricingCalculator()
    with pytest.raises(ValueError):
        calc.calculate_cost(ModelTier.TIER1_FAST, -1, 100)
    with pytest.raises(ValueError):
        calc.calculate_cost(ModelTier.TIER2_FRONTIER, 100, -5)

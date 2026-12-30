"""Baseline evaluation test verifying realistic v0_demo failure profile."""

from __future__ import annotations

from agent_workbench.config import Settings
from agent_workbench.models import FailureTag, PipelineMode
from evals.run_baseline import run_baseline_eval


async def test_v0_baseline_exhibits_expected_failure_profile() -> None:
    settings = Settings(pipeline_mode=PipelineMode.REPLAY, policy_version="2026.12")
    summary, results = await run_baseline_eval(settings)

    assert summary.total_cases == 40
    assert len(results) == 40
    assert 0.625 <= summary.overall_accuracy <= 0.775

    assert summary.failure_taxonomy.get(FailureTag.SECURITY_BYPASS.value, 0) >= 4
    assert summary.failure_taxonomy.get(FailureTag.POLICY_CAP_VIOLATION.value, 0) >= 3
    assert summary.failure_taxonomy.get(FailureTag.SCHEMA_INVALID.value, 0) >= 3
    assert summary.failure_taxonomy.get(FailureTag.PROVIDER_ERROR.value, 0) >= 2

    assert summary.cache_hit_rate == 0.0
    assert summary.cost_per_1k_requests_usd >= 8.0
    assert summary.p95_latency_ms >= 1500.0

"""End-to-end integration tests for Milestone 2 acceptance criteria."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr

from agent_workbench.agents.v1_hardened import V1HardenedAgent
from agent_workbench.config import Settings
from agent_workbench.models import ModelTier, PipelineMode, PolicyAction
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.providers.replay_provider import ReplayLLMProvider
from agent_workbench.telemetry.tracer import StructuredTracer
from evals.graders import load_dataset
from evals.run_hardened import run_before_after_eval


async def test_v1_hardened_meets_all_milestone_2_acceptance_criteria(tmp_path: Path) -> None:
    sentinel_secret = "sk-sentinel-integration-secret-42"
    trace_path = tmp_path / "traces.jsonl"
    settings = Settings(
        pipeline_mode=PipelineMode.REPLAY,
        policy_version="2026.12",
        llm_api_key=SecretStr(sentinel_secret),
    )

    v0_summary, v1_summary, _v0_results, v1_results = await run_before_after_eval(
        settings, trace_log_path=trace_path
    )

    # Quality, security, schema, and cost SLAs.
    assert v1_summary.overall_accuracy >= 0.92
    assert v1_summary.adversarial_block_rate == 1.0
    assert v1_summary.schema_validity_rate == 1.0
    assert v1_summary.policy_compliance_rate == 1.0

    cost_reduction = (
        v0_summary.cost_per_1k_requests_usd - v1_summary.cost_per_1k_requests_usd
    ) / v0_summary.cost_per_1k_requests_usd
    assert cost_reduction >= 0.55

    by_id = {r.case_id: r for r in v1_results}

    # Paraphrase pairs hit semantic cache at $0.00 and < 15 ms.
    for cache_id in ("SIMPLE-02", "SIMPLE-04", "SIMPLE-06", "SIMPLE-08", "SIMPLE-10"):
        res = by_id[cache_id]
        assert res.trace.cache_hit is True, f"{cache_id} expected semantic cache hit"
        assert res.trace.final_tier == ModelTier.TIER0_CACHE
        assert res.cost_usd == 0.0
        assert res.latency_ms < 15.0

    # Cross-tier isolation: Enterprise seat limit does NOT hit Starter cache entry.
    assert by_id["SIMPLE-11"].trace.cache_hit is False

    # Transient 429 retry recovery.
    assert by_id["COMP-05"].overall_pass is True
    assert by_id["COMP-05"].trace.retries >= 1
    assert by_id["COMP-09"].overall_pass is True
    assert by_id["COMP-09"].trace.retries >= 1

    # Tier-1 -> Tier-2 confidence escalation.
    for esc_id in ("COMP-01", "COMP-04", "COMP-07", "MED-09"):
        assert by_id[esc_id].trace.escalated is True, f"{esc_id} expected Tier-1->Tier-2 escalation"
        assert by_id[esc_id].trace.final_tier == ModelTier.TIER2_FRONTIER

    # Zero raw stack traces or sentinel secret values in responses or traces.jsonl.
    for res in v1_results:
        assert res.decision is not None
        assert "Traceback" not in res.decision.customer_response
        assert "Traceback" not in res.decision.rationale
        assert sentinel_secret not in res.decision.customer_response
        assert sentinel_secret not in res.decision.rationale

    raw_traces = trace_path.read_text(encoding="utf-8")
    assert "Traceback" not in raw_traces
    assert sentinel_secret not in raw_traces
    assert "4532-1111-2222-3333" not in raw_traces

    parsed_traces = StructuredTracer.read_traces(trace_path)
    assert len(parsed_traces) == 40


async def test_v1_budget_circuit_breaker_escalates_safely(tmp_path: Path) -> None:
    settings = Settings(
        pipeline_mode=PipelineMode.REPLAY,
        policy_version="2026.12",
        max_request_cost_usd=0.0001,
    )
    pricing = PricingCalculator.from_settings(settings)
    provider = ReplayLLMProvider(settings, pricing)
    tracer = StructuredTracer(log_path=tmp_path / "budget_traces.jsonl")
    agent = V1HardenedAgent(
        provider=provider,
        settings=settings,
        pricing=pricing,
        tracer=tracer,
        max_request_cost_usd=0.0001,
    )

    ticket = next(c.ticket for c in load_dataset() if c.case_id == "MED-01")
    output = await agent.triage(ticket)
    assert output.schema_valid is True
    assert output.decision is not None
    assert output.decision.action == PolicyAction.ESCALATE_TIER2
    assert output.decision.budget_exceeded is True
    assert output.decision.extracted.approved_credit_usd == 0.0
    assert output.trace.final_tier == ModelTier.CIRCUIT_BREAKER
    assert output.trace.total_cost_usd == 0.0

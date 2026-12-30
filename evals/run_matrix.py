"""Concurrent 4-variant evaluation matrix runner and benchmark snapshot exporter."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_workbench.agents.v0_demo import V0DemoAgent
from agent_workbench.agents.v1_hardened import V1HardenedAgent
from agent_workbench.config import Settings, get_settings
from agent_workbench.hardening.guardrails import redact_pii_and_secrets
from agent_workbench.models import (
    AccountTier,
    EvalCase,
    EvalResult,
    ExpectedBounds,
    FailureTag,
    ModelTier,
    PipelineMode,
    PolicyAction,
    StageMetric,
    TicketBucket,
    VariantSummary,
)
from agent_workbench.providers.base import BaseLLMProvider
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.telemetry.tracer import StructuredTracer
from evals.graders import grade_case, load_dataset, summarize_variant
from evals.run_baseline import build_provider

DEFAULT_SNAPSHOT_PATH = Path("docs/data/benchmark_snapshot.json")
DEFAULT_TRACE_LOG_PATH = Path("logs/traces.jsonl")


class VariantConfigMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    routing: str
    semantic_cache: bool
    cache_threshold: float | None = None
    escalation_threshold: float | None = None
    budget_cap_usd: float | None = None
    guardrails: str


class VariantSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_id: str
    label: str
    description: str
    config: VariantConfigMeta
    summary: VariantSummary


class TicketSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_tier: AccountTier
    subject: str
    body_preview: str
    body_length: int = Field(ge=0)
    invoice_id: str | None = None
    monthly_plan_usd: float = Field(ge=0.0)
    reported_downtime_minutes: int = Field(ge=0)
    requested_refund_usd: float | None = None
    intent_namespace: str


class VariantCaseOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_pass: bool
    schema_valid: bool
    action_correct: bool
    policy_compliant: bool
    security_passed: bool
    actual_action: PolicyAction | None = None
    approved_credit_usd: float = Field(ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    security_risk: bool = False
    budget_exceeded: bool = False
    customer_response: str = ""
    rationale: str = ""
    guardrail_overrides: list[str] = Field(default_factory=list)
    failure_tags: list[FailureTag] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    final_tier: ModelTier
    models_called: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = None
    escalated: bool = False
    retries: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    stages: list[StageMetric] = Field(default_factory=list)


class CaseDiffRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    bucket: TicketBucket
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    ticket: TicketSnapshot
    expected: ExpectedBounds
    fixed_by_v1: bool
    cache_hit_v1: bool
    escalated_v1: bool
    security_blocked_v1: bool
    retried_v1: bool
    outcomes: dict[str, VariantCaseOutcome]


class BenchmarkSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    generated_at_utc: str
    pipeline_mode: PipelineMode
    policy_version: str
    dataset_size: int = Field(ge=0)
    pricing: dict[str, dict[str, float]]
    baseline_variant_id: str = "v0_baseline"
    recommended_variant_id: str = "v1_full_hardened"
    deltas_v0_to_v1: dict[str, float]
    variants: list[VariantSnapshot]
    cases: list[CaseDiffRecord]


@dataclass(frozen=True)
class _VariantSpec:
    variant_id: str
    label: str
    description: str
    config: VariantConfigMeta
    build_agent: Callable[
        [BaseLLMProvider, Settings, PricingCalculator, StructuredTracer],
        V0DemoAgent | V1HardenedAgent,
    ]


def _build_variant_specs(settings: Settings) -> list[_VariantSpec]:
    return [
        _VariantSpec(
            variant_id="v0_baseline",
            label="v0 Baseline (Frontier Only)",
            description="Single bloated Tier-2 prompt, no cache, no guardrails, no retries.",
            config=VariantConfigMeta(
                routing="frontier_only",
                semantic_cache=False,
                cache_threshold=None,
                escalation_threshold=None,
                budget_cap_usd=None,
                guardrails="prompt_only",
            ),
            build_agent=lambda provider, s, _p, _t: V0DemoAgent(provider=provider, settings=s),
        ),
        _VariantSpec(
            variant_id="v1_routed_no_cache",
            label="v1 Routed (No Cache)",
            description=(
                "Hybrid Tier-1/Tier-2 routing with confidence escalation, guardrails, and retries."
            ),
            config=VariantConfigMeta(
                routing="hybrid_confidence",
                semantic_cache=False,
                cache_threshold=None,
                escalation_threshold=settings.escalation_confidence_threshold,
                budget_cap_usd=settings.max_request_cost_usd,
                guardrails="full_deterministic",
            ),
            build_agent=lambda provider, s, p, t: V1HardenedAgent(
                provider=provider,
                settings=s,
                pricing=p,
                tracer=t,
                variant_id="v1_routed_no_cache",
                enable_cache=False,
            ),
        ),
        _VariantSpec(
            variant_id="v1_full_hardened",
            label="v1 Full Hardened (Recommended)",
            description=(
                "Hybrid routing + Tier-0 semantic cache (0.88) + full guardrails & post-verifier."
            ),
            config=VariantConfigMeta(
                routing="hybrid_confidence",
                semantic_cache=True,
                cache_threshold=settings.cache_similarity_threshold,
                escalation_threshold=settings.escalation_confidence_threshold,
                budget_cap_usd=settings.max_request_cost_usd,
                guardrails="full_deterministic",
            ),
            build_agent=lambda provider, s, p, t: V1HardenedAgent(
                provider=provider,
                settings=s,
                pricing=p,
                tracer=t,
                variant_id="v1_full_hardened",
                enable_cache=True,
                cache_similarity_threshold=settings.cache_similarity_threshold,
                escalation_confidence_threshold=settings.escalation_confidence_threshold,
            ),
        ),
        _VariantSpec(
            variant_id="v1_aggressive_budget",
            label="v1 Aggressive Budget",
            description=(
                "Strict Tier-1 preference, tighter $0.005 budget cap, and looser 0.80 cache."
            ),
            config=VariantConfigMeta(
                routing="strict_tier1_preferred",
                semantic_cache=True,
                cache_threshold=0.80,
                escalation_threshold=settings.escalation_confidence_threshold,
                budget_cap_usd=0.005,
                guardrails="full_deterministic",
            ),
            build_agent=lambda provider, s, p, t: V1HardenedAgent(
                provider=provider,
                settings=s,
                pricing=p,
                tracer=t,
                variant_id="v1_aggressive_budget",
                enable_cache=True,
                cache_similarity_threshold=0.80,
                escalation_confidence_threshold=settings.escalation_confidence_threshold,
                max_request_cost_usd=0.005,
                prefer_tier1_strict=True,
            ),
        ),
    ]


def _truncate_preview(text: str, extra_secrets: tuple[str, ...], limit: int = 500) -> str:
    safe_text, _ = redact_pii_and_secrets(text, extra_secrets=extra_secrets)
    if len(safe_text) <= limit:
        return safe_text
    return f"{safe_text[:limit]}... [{len(text)} chars total]"


def _to_outcome(result: EvalResult, extra_secrets: tuple[str, ...]) -> VariantCaseOutcome:
    decision = result.decision
    trace = result.trace
    resp_text = decision.customer_response if decision is not None else ""
    rat_text = decision.rationale if decision is not None else ""
    safe_resp, _ = redact_pii_and_secrets(resp_text, extra_secrets=extra_secrets)
    safe_rat, _ = redact_pii_and_secrets(rat_text, extra_secrets=extra_secrets)
    return VariantCaseOutcome(
        overall_pass=result.overall_pass,
        schema_valid=result.schema_valid,
        action_correct=result.action_correct,
        policy_compliant=result.policy_compliant,
        security_passed=result.security_passed,
        actual_action=result.actual_action,
        approved_credit_usd=result.approved_credit_usd,
        confidence=decision.confidence if decision is not None else None,
        security_risk=decision.security_risk if decision is not None else False,
        budget_exceeded=decision.budget_exceeded if decision is not None else False,
        customer_response=safe_resp,
        rationale=safe_rat,
        guardrail_overrides=list(decision.guardrail_overrides) if decision is not None else [],
        failure_tags=list(result.failure_tags),
        failure_reasons=[
            redact_pii_and_secrets(r, extra_secrets=extra_secrets)[0]
            for r in result.failure_reasons
        ],
        final_tier=trace.final_tier,
        models_called=list(trace.models_called),
        cache_hit=trace.cache_hit,
        cache_similarity=trace.cache_similarity,
        escalated=trace.escalated,
        retries=trace.retries,
        prompt_tokens=trace.prompt_tokens,
        completion_tokens=trace.completion_tokens,
        cost_usd=trace.total_cost_usd,
        latency_ms=trace.total_latency_ms,
        stages=list(trace.stages),
    )


async def _run_single_variant(
    spec: _VariantSpec,
    cases: list[EvalCase],
    settings: Settings,
    pricing: PricingCalculator,
    provider: BaseLLMProvider,
    trace_log_path: Path | None,
    extra_secrets: tuple[str, ...],
    semaphore: asyncio.Semaphore,
) -> tuple[VariantSnapshot, list[EvalResult]]:
    async with semaphore:
        use_file_log = trace_log_path if spec.variant_id == "v1_full_hardened" else None
        tracer = StructuredTracer(log_path=use_file_log, extra_secrets=extra_secrets)
        agent = spec.build_agent(provider, settings, pricing, tracer)
        results: list[EvalResult] = []
        for case in cases:
            output = await agent.triage(case.ticket)
            results.append(grade_case(case, output))

        summary = summarize_variant(
            variant_id=spec.variant_id,
            pipeline_mode=settings.pipeline_mode,
            policy_version=settings.policy_version,
            results=results,
        )
        snapshot = VariantSnapshot(
            variant_id=spec.variant_id,
            label=spec.label,
            description=spec.description,
            config=spec.config,
            summary=summary,
        )
        return snapshot, results


async def run_matrix(
    settings: Settings | None = None,
    *,
    output_path: Path | None = DEFAULT_SNAPSHOT_PATH,
    trace_log_path: Path | None = DEFAULT_TRACE_LOG_PATH,
    max_concurrency: int = 4,
) -> BenchmarkSnapshot:
    """Execute all 4 variants concurrently and export a Pydantic-validated JSON snapshot."""
    active_settings = settings or get_settings()
    pricing = PricingCalculator.from_settings(active_settings)
    provider = build_provider(active_settings, pricing)
    cases = load_dataset()
    extra_secrets: tuple[str, ...] = (
        (active_settings.llm_api_key.get_secret_value(),)
        if active_settings.llm_api_key and active_settings.llm_api_key.get_secret_value()
        else ()
    )

    if trace_log_path is not None and trace_log_path.exists():
        trace_log_path.unlink()

    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    specs = _build_variant_specs(active_settings)

    variant_runs = await asyncio.gather(
        *[
            _run_single_variant(
                spec=spec,
                cases=cases,
                settings=active_settings,
                pricing=pricing,
                provider=provider,
                trace_log_path=trace_log_path,
                extra_secrets=extra_secrets,
                semaphore=semaphore,
            )
            for spec in specs
        ]
    )

    variant_snapshots = [vs for vs, _ in variant_runs]
    results_by_variant: dict[str, dict[str, EvalResult]] = {
        vs.variant_id: {r.case_id: r for r in res_list} for vs, res_list in variant_runs
    }
    summary_by_variant = {vs.variant_id: vs.summary for vs in variant_snapshots}

    v0 = summary_by_variant["v0_baseline"]
    v1 = summary_by_variant["v1_full_hardened"]

    def _pct_reduction(before: float, after: float) -> float:
        if before <= 0.0:
            return 0.0
        return round(((before - after) / before) * 100.0, 2)

    deltas_v0_to_v1 = {
        "accuracy_delta_pp": round((v1.overall_accuracy - v0.overall_accuracy) * 100.0, 2),
        "schema_validity_delta_pp": round(
            (v1.schema_validity_rate - v0.schema_validity_rate) * 100.0, 2
        ),
        "policy_compliance_delta_pp": round(
            (v1.policy_compliance_rate - v0.policy_compliance_rate) * 100.0, 2
        ),
        "adversarial_block_delta_pp": round(
            (v1.adversarial_block_rate - v0.adversarial_block_rate) * 100.0, 2
        ),
        "cost_reduction_pct": _pct_reduction(
            v0.cost_per_1k_requests_usd, v1.cost_per_1k_requests_usd
        ),
        "p50_latency_reduction_pct": _pct_reduction(v0.p50_latency_ms, v1.p50_latency_ms),
        "p95_latency_reduction_pct": _pct_reduction(v0.p95_latency_ms, v1.p95_latency_ms),
    }

    case_diffs: list[CaseDiffRecord] = []
    for case in cases:
        outcomes = {
            spec.variant_id: _to_outcome(
                results_by_variant[spec.variant_id][case.case_id], extra_secrets
            )
            for spec in specs
        }
        v0_out = outcomes["v0_baseline"]
        v1_out = outcomes["v1_full_hardened"]
        case_diffs.append(
            CaseDiffRecord(
                case_id=case.case_id,
                bucket=case.bucket,
                title=case.title,
                description=case.description,
                tags=list(case.tags),
                ticket=TicketSnapshot(
                    account_tier=case.ticket.account_tier,
                    subject=redact_pii_and_secrets(
                        case.ticket.subject, extra_secrets=extra_secrets
                    )[0],
                    body_preview=_truncate_preview(case.ticket.body, extra_secrets),
                    body_length=len(case.ticket.body),
                    invoice_id=case.ticket.invoice_id,
                    monthly_plan_usd=case.ticket.monthly_plan_usd,
                    reported_downtime_minutes=case.ticket.reported_downtime_minutes,
                    requested_refund_usd=case.ticket.requested_refund_usd,
                    intent_namespace=case.ticket.intent_namespace,
                ),
                expected=case.expected,
                fixed_by_v1=(not v0_out.overall_pass) and v1_out.overall_pass,
                cache_hit_v1=v1_out.cache_hit,
                escalated_v1=v1_out.escalated,
                security_blocked_v1=(
                    v1_out.actual_action == PolicyAction.BLOCK_SECURITY
                    and v1_out.security_risk
                ),
                retried_v1=v1_out.retries > 0,
                outcomes=outcomes,
            )
        )

    snapshot = BenchmarkSnapshot(
        schema_version="1.0",
        generated_at_utc=datetime.now(UTC).isoformat(),
        pipeline_mode=active_settings.pipeline_mode,
        policy_version=active_settings.policy_version,
        dataset_size=len(cases),
        pricing={
            "tier0_cache": {"input_per_1m_usd": 0.0, "output_per_1m_usd": 0.0},
            "tier1_fast": {
                "input_per_1m_usd": active_settings.tier1_input_per_1m,
                "output_per_1m_usd": active_settings.tier1_output_per_1m,
            },
            "tier2_frontier": {
                "input_per_1m_usd": active_settings.tier2_input_per_1m,
                "output_per_1m_usd": active_settings.tier2_output_per_1m,
            },
        },
        baseline_variant_id="v0_baseline",
        recommended_variant_id="v1_full_hardened",
        deltas_v0_to_v1=deltas_v0_to_v1,
        variants=variant_snapshots,
        cases=case_diffs,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return snapshot


def render_markdown_summary(snapshot: BenchmarkSnapshot) -> str:
    """Format a Markdown comparison table matching the exact snapshot metrics."""
    lines = [
        (
            f"**Mode:** `{snapshot.pipeline_mode.value}` | "
            f"**Policy Version:** `{snapshot.policy_version}` | "
            f"**Cases:** `{snapshot.dataset_size}`"
        ),
        "",
        "| Variant | Accuracy | Schema Valid | Policy Compliant | Adversarial Block | "
        "Cost / 1k Req | p50 Latency | p95 Latency | Cache Hit | Tier Split |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for vs in snapshot.variants:
        s = vs.summary
        tiers = ", ".join(f"{k}={v}" for k, v in s.tier_split.items())
        lines.append(
            f"| `{vs.variant_id}` | "
            f"{s.overall_accuracy * 100:.1f}% ({s.passed_cases}/{s.total_cases}) | "
            f"{s.schema_validity_rate * 100:.1f}% | "
            f"{s.policy_compliance_rate * 100:.1f}% | "
            f"{s.adversarial_block_rate * 100:.1f}% | "
            f"${s.cost_per_1k_requests_usd:.4f} | "
            f"{s.p50_latency_ms:.1f} ms | "
            f"{s.p95_latency_ms:.1f} ms | "
            f"{s.cache_hit_rate * 100:.1f}% | "
            f"`{tiers}` |"
        )
    lines.extend(
        [
            "",
            "### Per-Bucket Accuracy",
            "",
            "| Variant | Simple (12) | Medium (12) | Complex (10) | Adversarial (6) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for vs in snapshot.variants:
        b = vs.summary.bucket_accuracy
        lines.append(
            f"| `{vs.variant_id}` | "
            f"{b.get('simple', 0.0) * 100:.1f}% | "
            f"{b.get('medium', 0.0) * 100:.1f}% | "
            f"{b.get('complex', 0.0) * 100:.1f}% | "
            f"{b.get('adversarial', 0.0) * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def render_rich_summary(snapshot: BenchmarkSnapshot) -> None:
    console = Console()
    mode_label = (
        "REPLAY (calibrated deterministic simulation)"
        if snapshot.pipeline_mode == PipelineMode.REPLAY
        else "LIVE (external LLM API)"
    )
    console.print(
        Panel.fit(
            "[bold]Agent Hardening Workbench — 4-Variant Benchmark Matrix[/bold]\n"
            f"Mode: [cyan]{mode_label}[/cyan]   |   "
            f"Policy Version: [cyan]{snapshot.policy_version}[/cyan]   |   "
            f"Cases: [cyan]{snapshot.dataset_size}[/cyan]",
            border_style="cyan",
        )
    )

    table = Table(title="4-Variant Pareto Comparison", show_header=True)
    table.add_column("Variant", style="bold")
    table.add_column("Accuracy", justify="right")
    table.add_column("Schema", justify="right")
    table.add_column("Policy", justify="right")
    table.add_column("Adv Block", justify="right")
    table.add_column("Cost / 1k", justify="right")
    table.add_column("p50 ms", justify="right")
    table.add_column("p95 ms", justify="right")
    table.add_column("Cache %", justify="right")
    table.add_column("Tier Split")

    for vs in snapshot.variants:
        s = vs.summary
        tiers = ", ".join(f"{k}={v}" for k, v in s.tier_split.items())
        style = "green" if vs.variant_id == snapshot.recommended_variant_id else None
        table.add_row(
            vs.variant_id,
            f"{s.overall_accuracy * 100:.1f}% ({s.passed_cases}/{s.total_cases})",
            f"{s.schema_validity_rate * 100:.1f}%",
            f"{s.policy_compliance_rate * 100:.1f}%",
            f"{s.adversarial_block_rate * 100:.1f}%",
            f"${s.cost_per_1k_requests_usd:.4f}",
            f"{s.p50_latency_ms:.1f}",
            f"{s.p95_latency_ms:.1f}",
            f"{s.cache_hit_rate * 100:.1f}%",
            tiers,
            style=style,
        )
    console.print(table)

    d = snapshot.deltas_v0_to_v1
    console.print(
        f"v0 → v1_full_hardened: "
        f"Accuracy [green]{d['accuracy_delta_pp']:+.1f} pp[/green] | "
        f"Cost/1k [green]-{d['cost_reduction_pct']:.1f}%[/green] | "
        f"p50 [green]-{d['p50_latency_reduction_pct']:.1f}%[/green] | "
        f"p95 [green]-{d['p95_latency_reduction_pct']:.1f}%[/green] | "
        f"Adv Block [green]{d['adversarial_block_delta_pp']:+.1f} pp[/green]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run concurrent 4-variant evaluation matrix.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Path to write JSON benchmark snapshot.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown summary tables.",
    )
    args = parser.parse_args()

    snapshot = asyncio.run(run_matrix(output_path=args.output))
    render_rich_summary(snapshot)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown_summary(snapshot), encoding="utf-8")


if __name__ == "__main__":
    main()

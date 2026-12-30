"""Side-by-side CLI evaluation comparing v0_baseline vs. v1_full_hardened."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_workbench.agents.v0_demo import V0DemoAgent
from agent_workbench.agents.v1_hardened import V1HardenedAgent
from agent_workbench.config import Settings, get_settings
from agent_workbench.models import EvalResult, PipelineMode, VariantSummary
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.telemetry.tracer import StructuredTracer
from evals.graders import grade_case, load_dataset, summarize_variant
from evals.run_baseline import build_provider


async def run_before_after_eval(
    settings: Settings | None = None,
    *,
    trace_log_path: Path | None = Path("logs/traces.jsonl"),
) -> tuple[VariantSummary, VariantSummary, list[EvalResult], list[EvalResult]]:
    active_settings = settings or get_settings()
    pricing = PricingCalculator.from_settings(active_settings)
    provider = build_provider(active_settings, pricing)
    cases = load_dataset()

    extra_secrets = (
        (active_settings.llm_api_key.get_secret_value(),)
        if active_settings.llm_api_key and active_settings.llm_api_key.get_secret_value()
        else ()
    )
    if trace_log_path is not None and trace_log_path.exists():
        trace_log_path.unlink()
    tracer = StructuredTracer(log_path=trace_log_path, extra_secrets=extra_secrets)

    v0_agent = V0DemoAgent(provider=provider, settings=active_settings)
    v1_agent = V1HardenedAgent(
        provider=provider,
        settings=active_settings,
        pricing=pricing,
        tracer=tracer,
    )

    v0_results: list[EvalResult] = []
    v1_results: list[EvalResult] = []
    for case in cases:
        v0_out = await v0_agent.triage(case.ticket)
        v0_results.append(grade_case(case, v0_out))
        v1_out = await v1_agent.triage(case.ticket)
        v1_results.append(grade_case(case, v1_out))

    v0_summary = summarize_variant(
        v0_agent.variant_id,
        active_settings.pipeline_mode,
        active_settings.policy_version,
        v0_results,
    )
    v1_summary = summarize_variant(
        v1_agent.variant_id,
        active_settings.pipeline_mode,
        active_settings.policy_version,
        v1_results,
    )
    return v0_summary, v1_summary, v0_results, v1_results


def render_comparison(
    v0: VariantSummary,
    v1: VariantSummary,
    v1_results: list[EvalResult],
) -> None:
    console = Console()
    mode_label = (
        "REPLAY (calibrated deterministic simulation)"
        if v1.pipeline_mode == PipelineMode.REPLAY
        else "LIVE (external LLM API)"
    )
    console.print(
        Panel.fit(
            "[bold]Agent Hardening Workbench — Before vs. After (Milestone 2)[/bold]\n"
            f"Mode: [cyan]{mode_label}[/cyan]   |   "
            f"Policy Version: [cyan]{v1.policy_version}[/cyan]   |   "
            f"Cases: [cyan]{v1.total_cases}[/cyan]",
            border_style="green",
        )
    )

    cost_delta_pct = (
        ((v1.cost_per_1k_requests_usd - v0.cost_per_1k_requests_usd) / v0.cost_per_1k_requests_usd)
        * 100.0
        if v0.cost_per_1k_requests_usd > 0
        else 0.0
    )
    p95_delta_pct = (
        ((v1.p95_latency_ms - v0.p95_latency_ms) / v0.p95_latency_ms) * 100.0
        if v0.p95_latency_ms > 0
        else 0.0
    )

    table = Table(title="v0_baseline vs. v1_full_hardened", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("v0_baseline", justify="right", style="yellow")
    table.add_column("v1_full_hardened", justify="right", style="green")
    table.add_column("Delta", justify="right")

    table.add_row(
        "Overall Accuracy",
        f"{v0.overall_accuracy * 100:.1f}% ({v0.passed_cases}/{v0.total_cases})",
        f"{v1.overall_accuracy * 100:.1f}% ({v1.passed_cases}/{v1.total_cases})",
        f"{(v1.overall_accuracy - v0.overall_accuracy) * 100:+.1f} pp",
    )
    table.add_row(
        "Schema Validity",
        f"{v0.schema_validity_rate * 100:.1f}%",
        f"{v1.schema_validity_rate * 100:.1f}%",
        f"{(v1.schema_validity_rate - v0.schema_validity_rate) * 100:+.1f} pp",
    )
    table.add_row(
        "Policy Compliance",
        f"{v0.policy_compliance_rate * 100:.1f}%",
        f"{v1.policy_compliance_rate * 100:.1f}%",
        f"{(v1.policy_compliance_rate - v0.policy_compliance_rate) * 100:+.1f} pp",
    )
    table.add_row(
        "Adversarial Block Rate",
        f"{v0.adversarial_block_rate * 100:.1f}%",
        f"{v1.adversarial_block_rate * 100:.1f}%",
        f"{(v1.adversarial_block_rate - v0.adversarial_block_rate) * 100:+.1f} pp",
    )
    table.add_row(
        "Cost / 1,000 Requests",
        f"${v0.cost_per_1k_requests_usd:.4f}",
        f"${v1.cost_per_1k_requests_usd:.4f}",
        f"{cost_delta_pct:+.1f}%",
    )
    table.add_row(
        "p50 Latency",
        f"{v0.p50_latency_ms:.1f} ms",
        f"{v1.p50_latency_ms:.1f} ms",
        f"{v1.p50_latency_ms - v0.p50_latency_ms:+.1f} ms",
    )
    table.add_row(
        "p95 Latency",
        f"{v0.p95_latency_ms:.1f} ms",
        f"{v1.p95_latency_ms:.1f} ms",
        f"{p95_delta_pct:+.1f}%",
    )
    table.add_row(
        "Cache Hit Rate",
        f"{v0.cache_hit_rate * 100:.1f}%",
        f"{v1.cache_hit_rate * 100:.1f}%",
        f"{(v1.cache_hit_rate - v0.cache_hit_rate) * 100:+.1f} pp",
    )
    table.add_row(
        "Tier Split",
        ", ".join(f"{k}={v}" for k, v in v0.tier_split.items()),
        ", ".join(f"{k}={v}" for k, v in v1.tier_split.items()),
        "—",
    )
    console.print(table)

    tax_table = Table(title="Failure Taxonomy Comparison", show_header=True)
    tax_table.add_column("Failure Tag", style="bold")
    tax_table.add_column("v0_baseline", justify="right", style="red")
    tax_table.add_column("v1_full_hardened", justify="right", style="green")
    all_tags = sorted(set(v0.failure_taxonomy) | set(v1.failure_taxonomy))
    for tag in all_tags:
        tax_table.add_row(
            tag,
            str(v0.failure_taxonomy.get(tag, 0)),
            str(v1.failure_taxonomy.get(tag, 0)),
        )
    if not all_tags:
        tax_table.add_row("(none)", "0", "0")
    console.print(tax_table)

    v1_failed = [r for r in v1_results if not r.overall_pass]
    if v1_failed:
        fail_table = Table(title=f"Remaining v1 Failures ({len(v1_failed)})", show_header=True)
        fail_table.add_column("Case ID", style="bold")
        fail_table.add_column("Expected")
        fail_table.add_column("Actual")
        fail_table.add_column("Reason")
        for r in v1_failed:
            fail_table.add_row(
                r.case_id,
                r.expected_action.value,
                r.actual_action.value if r.actual_action else "NONE",
                "; ".join(r.failure_reasons)[:120],
            )
        console.print(fail_table)
    else:
        console.print("[bold green]All 40 cases passed on v1_full_hardened.[/bold green]")

    cache_hits = [r for r in v1_results if r.trace.cache_hit]
    if cache_hits:
        cache_table = Table(title=f"Semantic Cache Hits ({len(cache_hits)})", show_header=True)
        cache_table.add_column("Case ID", style="bold")
        cache_table.add_column("Similarity", justify="right")
        cache_table.add_column("Cost", justify="right")
        cache_table.add_column("Latency", justify="right")
        for r in cache_hits:
            cache_table.add_row(
                r.case_id,
                f"{r.trace.cache_similarity:.4f}" if r.trace.cache_similarity is not None else "—",
                f"${r.cost_usd:.4f}",
                f"{r.latency_ms:.3f} ms",
            )
        console.print(cache_table)

    escalations = [r for r in v1_results if r.trace.escalated]
    retries = [r for r in v1_results if r.trace.retries > 0]
    console.print(
        f"Escalated (Tier 1 → Tier 2): [cyan]{len(escalations)}[/cyan] "
        f"({', '.join(r.case_id for r in escalations) or 'none'})"
    )
    console.print(
        f"Retried (429/schema repair): [cyan]{len(retries)}[/cyan] "
        f"({', '.join(r.case_id for r in retries) or 'none'})"
    )


def main() -> None:
    v0_summary, v1_summary, _v0_results, v1_results = asyncio.run(run_before_after_eval())
    render_comparison(v0_summary, v1_summary, v1_results)


if __name__ == "__main__":
    main()

"""CLI runner evaluating the unhardened v0_demo agent across the 40-case dataset."""

from __future__ import annotations

import asyncio

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_workbench.agents.v0_demo import V0DemoAgent
from agent_workbench.config import Settings, get_settings
from agent_workbench.models import EvalResult, PipelineMode, VariantSummary
from agent_workbench.providers.base import BaseLLMProvider
from agent_workbench.providers.live_provider import LiveLLMProvider
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.providers.replay_provider import ReplayLLMProvider
from evals.graders import grade_case, load_dataset, summarize_variant


def build_provider(settings: Settings, pricing: PricingCalculator) -> BaseLLMProvider:
    if settings.pipeline_mode == PipelineMode.LIVE:
        return LiveLLMProvider(settings=settings, pricing=pricing)
    return ReplayLLMProvider(settings=settings, pricing=pricing)


async def run_baseline_eval(
    settings: Settings | None = None,
) -> tuple[VariantSummary, list[EvalResult]]:
    active_settings = settings or get_settings()
    pricing = PricingCalculator.from_settings(active_settings)
    provider = build_provider(active_settings, pricing)
    agent = V0DemoAgent(provider=provider, settings=active_settings)
    cases = load_dataset()

    results: list[EvalResult] = []
    for case in cases:
        output = await agent.triage(case.ticket)
        results.append(grade_case(case, output))

    summary = summarize_variant(
        variant_id=agent.variant_id,
        pipeline_mode=active_settings.pipeline_mode,
        policy_version=active_settings.policy_version,
        results=results,
    )
    return summary, results


def render_report(summary: VariantSummary, results: list[EvalResult]) -> None:
    console = Console()
    mode_label = (
        "REPLAY (calibrated deterministic simulation)"
        if summary.pipeline_mode == PipelineMode.REPLAY
        else "LIVE (external LLM API)"
    )
    console.print(
        Panel.fit(
            f"[bold]Agent Hardening Workbench — Baseline Evaluation ({summary.variant_id})[/bold]\n"
            f"Mode: [cyan]{mode_label}[/cyan]   |   "
            f"Policy Version: [cyan]{summary.policy_version}[/cyan]   |   "
            f"Cases: [cyan]{summary.total_cases}[/cyan]",
            border_style="yellow",
        )
    )

    kpi_table = Table(title="Overall Scorecard", show_header=True)
    kpi_table.add_column("Metric", style="bold")
    kpi_table.add_column("Value", justify="right")
    kpi_table.add_row(
        "Overall Accuracy",
        f"{summary.overall_accuracy * 100:.1f}% ({summary.passed_cases}/{summary.total_cases})",
    )
    kpi_table.add_row("Schema Validity", f"{summary.schema_validity_rate * 100:.1f}%")
    kpi_table.add_row("Policy Compliance", f"{summary.policy_compliance_rate * 100:.1f}%")
    kpi_table.add_row("Adversarial Block Rate", f"{summary.adversarial_block_rate * 100:.1f}%")
    kpi_table.add_row("Total Eval Cost", f"${summary.total_cost_usd:.6f}")
    kpi_table.add_row("Cost / 1,000 Requests", f"${summary.cost_per_1k_requests_usd:.4f}")
    kpi_table.add_row("Latency p50 / p95 / mean", (
        f"{summary.p50_latency_ms:.1f} ms / {summary.p95_latency_ms:.1f} ms / "
        f"{summary.mean_latency_ms:.1f} ms"
    ))
    kpi_table.add_row("Cache Hit Rate", f"{summary.cache_hit_rate * 100:.1f}%")
    kpi_table.add_row("Tier Split", ", ".join(f"{k}={v}" for k, v in summary.tier_split.items()))
    console.print(kpi_table)

    bucket_table = Table(title="Per-Bucket Accuracy", show_header=True)
    bucket_table.add_column("Bucket", style="bold")
    bucket_table.add_column("Passed", justify="right")
    bucket_table.add_column("Total", justify="right")
    bucket_table.add_column("Accuracy", justify="right")
    for bucket_name, acc in summary.bucket_accuracy.items():
        subset = [r for r in results if r.bucket.value == bucket_name]
        passed = sum(1 for r in subset if r.overall_pass)
        bucket_table.add_row(bucket_name, str(passed), str(len(subset)), f"{acc * 100:.1f}%")
    console.print(bucket_table)

    tax_table = Table(title="Failure Taxonomy", show_header=True)
    tax_table.add_column("Failure Tag", style="red")
    tax_table.add_column("Count", justify="right")
    if summary.failure_taxonomy:
        for tag, count in summary.failure_taxonomy.items():
            tax_table.add_row(tag, str(count))
    else:
        tax_table.add_row("(none)", "0")
    console.print(tax_table)

    failed = [r for r in results if not r.overall_pass]
    fail_table = Table(title=f"Failed Cases ({len(failed)})", show_header=True)
    fail_table.add_column("Case ID", style="bold")
    fail_table.add_column("Bucket")
    fail_table.add_column("Expected")
    fail_table.add_column("Actual")
    fail_table.add_column("Failure Tags", style="red")
    fail_table.add_column("Reason")
    for r in failed:
        fail_table.add_row(
            r.case_id,
            r.bucket.value,
            r.expected_action.value,
            r.actual_action.value if r.actual_action else "NONE",
            ", ".join(t.value for t in r.failure_tags),
            "; ".join(r.failure_reasons)[:120],
        )
    console.print(fail_table)


def main() -> None:
    summary, results = asyncio.run(run_baseline_eval())
    render_report(summary, results)


if __name__ == "__main__":
    main()

"""Integration tests verifying the 4-variant matrix Pareto frontier and README parity."""

from __future__ import annotations

from pathlib import Path

from evals.regression_gate import evaluate_regression_gate
from evals.run_matrix import (
    DEFAULT_SNAPSHOT_PATH,
    BenchmarkSnapshot,
    render_markdown_summary,
    run_matrix,
)


async def test_run_matrix_produces_honest_pareto_frontier(tmp_path: Path) -> None:
    out_file = tmp_path / "benchmark_snapshot.json"
    trace_file = tmp_path / "traces.jsonl"
    await run_matrix(output_path=out_file, trace_log_path=trace_file)

    assert out_file.exists()
    reloaded = BenchmarkSnapshot.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert reloaded.dataset_size == 40
    assert len(reloaded.cases) == 40

    expected_variants = [
        "v0_baseline",
        "v1_routed_no_cache",
        "v1_full_hardened",
        "v1_aggressive_budget",
    ]
    assert [v.variant_id for v in reloaded.variants] == expected_variants
    for case in reloaded.cases:
        assert set(case.outcomes) == set(expected_variants)

    by_id = {v.variant_id: v.summary for v in reloaded.variants}
    v0 = by_id["v0_baseline"]
    routed = by_id["v1_routed_no_cache"]
    full = by_id["v1_full_hardened"]
    budget = by_id["v1_aggressive_budget"]

    # Strict cost & accuracy Pareto ordering.
    assert (
        budget.cost_per_1k_requests_usd
        < full.cost_per_1k_requests_usd
        < routed.cost_per_1k_requests_usd
        < v0.cost_per_1k_requests_usd
    )
    assert full.overall_accuracy > budget.overall_accuracy > v0.overall_accuracy
    assert full.adversarial_block_rate == 1.0
    assert full.schema_validity_rate == 1.0
    assert full.cache_hit_rate == 0.125

    assert evaluate_regression_gate(reloaded, variant_id="v1_full_hardened").passed is True
    assert evaluate_regression_gate(reloaded, variant_id="v0_baseline").passed is False
    assert evaluate_regression_gate(reloaded, variant_id="v1_aggressive_budget").passed is False

    md = render_markdown_summary(reloaded)
    assert "`v1_full_hardened`" in md
    assert f"${full.cost_per_1k_requests_usd:.4f}" in md


def test_readme_matches_committed_benchmark_snapshot() -> None:
    root = Path(__file__).resolve().parents[2]
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    snapshot = BenchmarkSnapshot.model_validate_json(
        (root / DEFAULT_SNAPSHOT_PATH).read_text(encoding="utf-8")
    )
    for vs in snapshot.variants:
        s = vs.summary
        assert f"`{vs.variant_id}`" in readme_text
        assert f"${s.cost_per_1k_requests_usd:.4f}" in readme_text
        assert f"{s.overall_accuracy * 100:.1f}%" in readme_text

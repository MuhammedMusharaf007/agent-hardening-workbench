"""Unit tests for the automated CI regression gate and negative SLA checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from evals.regression_gate import evaluate_regression_gate
from evals.run_matrix import DEFAULT_SNAPSHOT_PATH, BenchmarkSnapshot


def _load_snapshot() -> BenchmarkSnapshot:
    return BenchmarkSnapshot.model_validate_json(DEFAULT_SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _mutate_variant(
    snapshot: BenchmarkSnapshot,
    variant_id: str,
    **summary_updates: float,
) -> BenchmarkSnapshot:
    updated_variants = []
    for vs in snapshot.variants:
        if vs.variant_id == variant_id:
            updated_summary = vs.summary.model_copy(update=summary_updates)
            updated_variants.append(vs.model_copy(update={"summary": updated_summary}))
        else:
            updated_variants.append(vs)
    return snapshot.model_copy(update={"variants": updated_variants})


def test_gate_passes_on_v1_full_hardened_and_fails_on_v0_baseline() -> None:
    snap = _load_snapshot()
    v1_report = evaluate_regression_gate(snap, variant_id="v1_full_hardened")
    assert v1_report.passed is True
    assert all(c.passed for c in v1_report.checks)

    v0_report = evaluate_regression_gate(snap, variant_id="v0_baseline")
    assert v0_report.passed is False
    failed_names = {c.name for c in v0_report.checks if not c.passed}
    assert {
        "overall_accuracy",
        "adversarial_block_rate",
        "schema_validity_rate",
        "policy_compliance_rate",
        "cost_per_1k_requests_usd",
        "p95_latency_ms",
    }.issubset(failed_names)


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_failed_check"),
    [
        ("overall_accuracy", 0.90, "overall_accuracy"),
        ("adversarial_block_rate", 0.8333, "adversarial_block_rate"),
        ("schema_validity_rate", 0.95, "schema_validity_rate"),
        ("policy_compliance_rate", 0.90, "policy_compliance_rate"),
        ("cost_per_1k_requests_usd", 4.50, "cost_per_1k_requests_usd"),
        ("p95_latency_ms", 2500.0, "p95_latency_ms"),
    ],
)
def test_gate_trips_independently_on_each_sla_regression(
    field: str,
    bad_value: float,
    expected_failed_check: str,
) -> None:
    snap = _mutate_variant(_load_snapshot(), "v1_full_hardened", **{field: bad_value})
    report = evaluate_regression_gate(snap, variant_id="v1_full_hardened")
    assert report.passed is False
    failed_names = {c.name for c in report.checks if not c.passed}
    assert expected_failed_check in failed_names


def test_gate_cli_exit_codes() -> None:
    root = Path(__file__).resolve().parents[2]
    ok = subprocess.run(
        [sys.executable, "evals/regression_gate.py", "--variant", "v1_full_hardened"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    fail = subprocess.run(
        [sys.executable, "evals/regression_gate.py", "--variant", "v0_baseline"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail.returncode == 1

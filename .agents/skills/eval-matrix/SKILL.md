---
name: eval-matrix
description: Run the concurrent 4-variant hardening benchmark sweep, update docs/data/benchmark_snapshot.json, verify README metric parity, and execute the CI regression gate.
---

# Eval Matrix Skill

Use this workflow whenever modifying agent routing, caching, guardrails, prompts, policy rules, or pricing in `agent-hardening-workbench`.

## 1. Run the 4-Variant Matrix

Execute all 4 configurations (`v0_baseline`, `v1_routed_no_cache`, `v1_full_hardened`, `v1_aggressive_budget`) concurrently against the 40-case dataset in `evals/dataset.json`:

```bash
uv run python evals/run_matrix.py
```

By default this runs in `PIPELINE_MODE=replay` (deterministic calibrated simulation), writes structured `v1_full_hardened` telemetry to `logs/traces.jsonl`, and exports the Pydantic-validated snapshot to `docs/data/benchmark_snapshot.json`.

To also emit standalone Markdown tables:

```bash
uv run python evals/run_matrix.py --markdown-out /tmp/matrix_summary.md
```

To run against a live LLM API endpoint (requires secrets in env / Antigravity Project Settings):

```bash
PIPELINE_MODE=live uv run python evals/run_matrix.py --output docs/data/benchmark_snapshot_live.json
```

Keep `replay` and `live` snapshots honestly labeled and never mix metrics across modes.

## 2. Verify the CI Regression Gate

Check the production candidate (must exit `0`):

```bash
uv run python evals/regression_gate.py
```

Confirm negative enforcement against the baseline and aggressive budget variants (both must exit `1`):

```bash
uv run python evals/regression_gate.py --variant v0_baseline
uv run python evals/regression_gate.py --variant v1_aggressive_budget
```

## 3. Sync Portfolio Documentation & Tests

1. Update any benchmark tables in `README.md`, `docs/ADR-001-tiered-routing.md`, `docs/ADR-002-semantic-cache-safety.md`, and `docs/FAILURE-MODES.md` strictly from `docs/data/benchmark_snapshot.json`. Never invent or hand-round metrics.
2. Run the full linter and test suite (including metric parity validation):

```bash
uv run ruff check . && uv run pytest -v
```

3. Verify the reproducible 4-act CLI walkthrough runs cleanly:

```bash
uv run python scripts/run_before_after_demo.py
```

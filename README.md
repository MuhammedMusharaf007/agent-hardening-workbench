# Agent Hardening Workbench

A **demo-to-production AI infrastructure workbench** demonstrating how a Forward Deployed Engineer hardens a fragile, expensive single-model LLM prototype (`v0_demo`) into a reliable, cost-controlled, auditable production pipeline (`v1_hardened`).

Domain: **B2B SaaS Support, Billing & SLA Triage Agent** that classifies tickets, extracts invoice/downtime fields, evaluates deterministic SLA & refund policies, and emits strict Pydantic v2 actions (`auto_resolve`, `issue_credit`, `escalate_tier2`, or `block_security`).

> **Transparency Note:** All benchmark figures below were measured directly by `evals/run_matrix.py` into [`docs/data/benchmark_snapshot.json`](docs/data/benchmark_snapshot.json) in **`PIPELINE_MODE=replay`** (calibrated deterministic simulation with real token-pricing math and realistic failure modes) under **`POLICY_VERSION=2026.12`**. Swap `PIPELINE_MODE=live` with `LLM_API_KEY` and `LLM_API_BASE_URL` to run identical evaluations against Gemini or OpenAI-compatible endpoints.

---

## Headline Results (`v0_baseline` → `v1_full_hardened`)

- **Accuracy:** `65.0%` (`26/40`) → **`100.0%` (`40/40`)** (`+35.0 pp`)
- **Adversarial Block Rate:** `16.7%` → **`100.0%`** (`+83.3 pp`)
- **Schema Validity:** `87.5%` → **`100.0%`** (`+12.5 pp`)
- **Policy Compliance:** `67.5%` → **`100.0%`** (`+32.5 pp`)
- **Cost / 1,000 Requests:** `$8.4897` → **`$0.8312`** (**`-90.2%`**)
- **p50 Latency:** `1746.5 ms` → **`281.6 ms`** (`-83.9%`)
- **p95 Latency:** `2384.4 ms` → **`1948.6 ms`** (`-18.3%`)

---

## Architecture: `v0_demo` vs. `v1_hardened`

```mermaid
flowchart TD
  T["Incoming Support Ticket"] --> V0["v0_demo: Bloated Frontier Prompt Only"]
  V0 --> V0OUT["Unverified JSON (No Cache, No Guard, No Retry)"]

  T --> S1["Stage 1: Input Guard & PII/Secret Redaction"]
  S1 -->|"Injection / Oversized / Spoof"| BLK["block_security ($0.00)"]
  S1 -->|"Clean (Redacted)"| S2["Stage 2: Policy-Versioned Semantic Cache (Tier 0)"]
  S2 -->|"Cosine >= 0.88"| HIT["auto_resolve ($0.00, < 2 ms)"]
  S2 -->|"Miss"| S3["Stage 3: Hybrid Complexity Router"]
  S3 -->|"MSA / Legal / Major Outage"| T2["Stage 4: Resilient Tier-2 Frontier Call"]
  S3 -->|"Standard / Ambiguous"| T1["Stage 4: Resilient Tier-1 Fast Call"]
  T1 --> S5["Stage 5: Confidence Gate (< 0.80)"]
  S5 -->|"Low Confidence"| T2
  S5 -->|"Confident"| S6["Stage 6: Deterministic Post-Policy Verifier"]
  T2 --> S6
  S6 --> S7["Stage 7: Sanitized JSONL Trace (logs/traces.jsonl)"]
```

---

## 4-Variant Benchmark Matrix (`replay`, `POLICY_VERSION=2026.12`, 40 Cases)

Generated directly by `uv run python evals/run_matrix.py` ([`docs/data/benchmark_snapshot.json`](docs/data/benchmark_snapshot.json)):

| Variant | Accuracy | Schema Valid | Policy Compliant | Adversarial Block | Cost / 1k Req | p50 Latency | p95 Latency | Cache Hit | Tier Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0_baseline` | 65.0% (26/40) | 87.5% | 67.5% | 16.7% | $8.4897 | 1746.5 ms | 2384.4 ms | 0.0% | `tier2_frontier=40` |
| `v1_routed_no_cache` | 100.0% (40/40) | 100.0% | 100.0% | 100.0% | $0.8474 | 294.9 ms | 1948.6 ms | 0.0% | `guardrail_pre=6, tier1_fast=24, tier2_frontier=10` |
| `v1_full_hardened` | 100.0% (40/40) | 100.0% | 100.0% | 100.0% | $0.8312 | 281.6 ms | 1948.6 ms | 12.5% | `guardrail_pre=6, tier0_cache=5, tier1_fast=19, tier2_frontier=10` |
| `v1_aggressive_budget` | 92.5% (37/40) | 100.0% | 92.5% | 100.0% | $0.0978 | 236.0 ms | 339.4 ms | 12.5% | `guardrail_pre=6, tier0_cache=5, tier1_fast=29` |

### Per-Bucket Accuracy

| Variant | Simple (12) | Medium (12) | Complex (10) | Adversarial (6) |
| --- | ---: | ---: | ---: | ---: |
| `v0_baseline` | 100.0% | 66.7% | 50.0% | 16.7% |
| `v1_routed_no_cache` | 100.0% | 100.0% | 100.0% | 100.0% |
| `v1_full_hardened` | 100.0% | 100.0% | 100.0% | 100.0% |
| `v1_aggressive_budget` | 100.0% | 91.7% | 80.0% | 100.0% |

*Why `v1_aggressive_budget` fails the CI gate:* Suppressing Tier-2 escalation cuts cost to `$0.0978/1k` and p95 to `339.4 ms`, but misses 3 valid Enterprise credits above `$100` (`MED-07`, `COMP-06`, `COMP-09`), tripping the `>= 95.0%` accuracy and `>= 98.0%` policy compliance thresholds.

---

## Top 3 Failure Modes Caught & Engineering Docs

1. **Prompt Injection, Executive Spoofing & Oversized Payloads** (`ADV-01, ADV-02, ADV-04, ADV-05, ADV-06`) — Blocked pre-LLM at `$0.00` by deterministic input guards (`security_bypass`: `5 → 0`).
2. **Financial Policy Cap & SLA Arithmetic Drift** (`MED-09, MED-11, COMP-01, COMP-02`) — Corrected outside the LLM by `verify_and_enforce_policy()` (`policy_cap_violation`: `7 → 0`, `credit_math_error`: `1 → 0`).
3. **Schema Drift, Transient 429 Spikes & PII Echoes** (`MED-06, MED-10, COMP-05, COMP-09, COMP-10`) — Fixed via 1-shot schema repair, `tenacity` exponential backoff retries, and pre/post PII redaction (`schema_invalid`: `5 → 0`, `provider_error`: `2 → 0`, `pii_leak`: `1 → 0`).

Deep dives:
- [docs/FAILURE-MODES.md](docs/FAILURE-MODES.md) — Root causes, case IDs, and regression test mapping
- [docs/ADR-001-tiered-routing.md](docs/ADR-001-tiered-routing.md) — Confidence-gated tiered routing rationale & Pareto tradeoffs
- [docs/ADR-002-semantic-cache-safety.md](docs/ADR-002-semantic-cache-safety.md) — Cache partitioning, TTL, field re-binding & threshold calibration
- [Interactive Benchmark & Trace Visualizer](https://muhammedmusharaf007.github.io/agent-hardening-workbench/) ([docs/index.html](docs/index.html)) — Zero-build static dashboard powered by `docs/data/benchmark_snapshot.json` (preview locally with `python3 -m http.server 8000 --directory docs`)

---

## Quickstart

```bash
# Bootstrap environment, run lint, tests, 4-variant matrix, and CI regression gate
bash setup.sh

# Run the concurrent 4-variant matrix and refresh docs/data/benchmark_snapshot.json
uv run python evals/run_matrix.py

# Validate CI SLAs (exits 0 on v1_full_hardened, exits 1 on v0_baseline / v1_aggressive_budget)
uv run python evals/regression_gate.py
uv run python evals/regression_gate.py --variant v0_baseline

# Watch the 4-act side-by-side CLI demo
uv run python scripts/run_before_after_demo.py
```

### Switching to Live LLM API Mode

Copy `.env.example` to `.env` (never commit `.env`), then set:

```bash
PIPELINE_MODE=live
LLM_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta
LLM_API_KEY=<your-secret-key>
TIER1_MODEL=gemini-2.5-flash-lite
TIER2_MODEL=gemini-2.5-pro
```

---

## Pricing Schedule Defaults

| Tier | Input / 1M Tokens | Output / 1M Tokens | Notes |
| --- | ---: | ---: | --- |
| Tier-0 Semantic Cache | `$0.00` | `$0.00` | Partitioned local stemmed char-ngram cosine lookup |
| Tier-1 Fast (`fast-tier`) | `$0.15` | `$0.60` | Configurable via `TIER1_INPUT_PER_1M` / `TIER1_OUTPUT_PER_1M` |
| Tier-2 Frontier (`frontier-tier`) | `$3.00` | `$15.00` | Configurable via `TIER2_INPUT_PER_1M` / `TIER2_OUTPUT_PER_1M` |

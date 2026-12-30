# ADR-001: Hybrid Tiered Routing with Confidence-Gated Escalation

- **Status:** Accepted
- **Date:** 2026-12-30
- **Context Mode:** `PIPELINE_MODE=replay`, `POLICY_VERSION=2026.12` (40-case benchmark)

## Context

Prototype `v0_baseline` sends every support, billing, and SLA ticket directly to an expensive Tier-2 frontier model (`$3.00 / 1M` input, `$15.00 / 1M` output) with a single bloated handbook prompt (~7,200 characters). That yields poor unit economics (`$8.4897` per 1,000 requests), slow median latency (`1746.5 ms`), and still fails 14 of 40 evaluation cases because prompt-only instructions cannot reliably enforce security boundaries, policy ceilings, or schema contracts.

We evaluated four routing strategies concurrently using `evals/run_matrix.py`:

| Variant | Routing Policy | Accuracy | Cost / 1k Req | p50 ms | p95 ms | Tier Split |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `v0_baseline` | Frontier Tier-2 only | `65.0%` (`26/40`) | `$8.4897` | `1746.5` | `2384.4` | `tier2_frontier=40` |
| `v1_routed_no_cache` | Hybrid + confidence (`>= 0.80`) | `100.0%` (`40/40`) | `$0.8474` | `294.9` | `1948.6` | `guardrail_pre=6, tier1_fast=24, tier2_frontier=10` |
| `v1_full_hardened` | Hybrid + confidence + Tier-0 cache (`0.88`) | `100.0%` (`40/40`) | `$0.8312` | `281.6` | `1948.6` | `guardrail_pre=6, tier0_cache=5, tier1_fast=19, tier2_frontier=10` |
| `v1_aggressive_budget` | Strict Tier-1 preferred (`floor=0.55`, cap `$0.005`) | `92.5%` (`37/40`) | `$0.0978` | `236.0` | `339.4` | `guardrail_pre=6, tier0_cache=5, tier1_fast=29` |

*(Measured from `docs/data/benchmark_snapshot.json` in `replay` mode.)*

## Decision

Adopt **hybrid complexity routing with confidence-gated Tier-1 → Tier-2 escalation** (`ComplexityRouter` in `src/agent_workbench/hardening/router.py`), paired with deterministic pre-guards and post-policy verification:

1. **Pre-LLM Block (`guardrail_pre`):** Known prompt injections, authority spoofing, data fishing, currency parser attacks, delimiter injections, and oversized payloads are blocked deterministically at `$0.00` before touching any model (`6/40` cases).
2. **Tier-0 Semantic Cache (`tier0_cache`):** Eligible paraphrased FAQ tickets return verified `auto_resolve` decisions at `$0.00` and `< 2 ms` (`5/40` cases on `v1_full_hardened`).
3. **Deterministic Direct Tier-2 Triggers:** Tickets citing custom MSA addendums, legal/chargeback disputes, or Enterprise major outages (`> 240 min`) bypass Tier-1 and route straight to `tier2_frontier`, avoiding wasted round-trips (`COMP-02`, `COMP-03`, `COMP-08`).
4. **Tier-1 First + Confidence Gate (`0.80`):** All other tickets execute on `tier1_fast` (`$0.15 / 1M` input, `$0.60 / 1M` output). When Tier-1 reports `confidence < 0.80`, the agent escalates to `tier2_frontier` (`MED-07`, `MED-09`, `COMP-01`, `COMP-04`, `COMP-06`, `COMP-07`, `COMP-09`).
5. **Post-LLM Verifier Outside the Model:** Regardless of which model responded, `verify_and_enforce_policy()` enforces SLA arithmetic, tier auto-caps (`$100` Starter/Pro, `$250` Enterprise), and mandatory escalations.

## Alternatives Rejected

- **Single-Frontier (`v0_baseline`):** `10.2×` more expensive than `v1_full_hardened` (`$8.4897` vs. `$0.8312` per 1k requests) and `6.2×` slower at p50 while scoring `35.0 pp` lower.
- **Prompt-Only Routing:** Asking the LLM to self-route creates circular failure modes on adversarial and ambiguous tickets.
- **Strict Tier-1 Preferred (`v1_aggressive_budget`):** Drops cost to `$0.0978/1k` and p95 to `339.4 ms`, but sacrifices `7.5 pp` of accuracy (`37/40`) by leaving Enterprise credits above `$100` (`MED-07` `$120`, `COMP-06` `$180`, `COMP-09` `$210`) conservatively escalated instead of auto-approved. It correctly fails the `>= 95.0%` CI regression gate.

## Consequences

- `v1_full_hardened` cuts cost per 1,000 requests by **`90.21%`** and p50 latency by **`83.87%`** with **`100.0%`** accuracy, schema validity, policy compliance, and adversarial block rate.
- Tail latency (p95 `1948.6 ms`, `-18.28%` vs. `v0_baseline`) reflects legitimate multi-hop Tier-1 → Tier-2 escalations on complex tickets; future work can parallelize risk-scoring or add speculative Tier-2 prefetching if stricter p95 SLAs are required.

# ADR-002: Safe Policy-Versioned Semantic Caching

- **Status:** Accepted
- **Date:** 2026-12-30
- **Context Mode:** `PIPELINE_MODE=replay`, `POLICY_VERSION=2026.12` (40-case benchmark)

## Context

Naive semantic caches keyed only by raw text cosine similarity introduce severe enterprise production bugs:

1. **Cross-Tier Entitlement Leakage:** A Starter seat-limit answer (`10 seats`) served to an Enterprise tenant (`SIMPLE-07` vs. `SIMPLE-11`, cosine similarity `1.0000` on raw wording!).
2. **Stale Policy Drift:** Policy or pricing updates continue serving obsolete answers until manual flushes.
3. **Cache Poisoning & Action Replay:** Caching `block_security`, `escalate_tier2`, or monetary `issue_credit` decisions can replay unauthorized credits or turn transient errors into persistent outages.
4. **Cross-Account Metadata Leakage:** Returning a cached decision carrying the original ticket's `ticket_id` or `invoice_id` (`INV-2026-3003` leaking onto `SIMPLE-04`).
5. **PII Contamination:** Storing customer card PANs or sensitive payloads inside shared vector indices.

## Decision

Implement `SemanticCache` (`src/agent_workbench/hardening/semantic_cache.py`) with strict partitioning, eligibility gating, field re-binding, and zero-download deterministic embeddings:

1. **Strict Partition Isolation Key:** Every lookup and write is scoped strictly to `(policy_version, account_tier, intent_namespace)`. Changing `POLICY_VERSION` (e.g., `2026.12` → `2027.01`) automatically namespaces fresh entries without flushing stale shards.
2. **Strict Eligibility & Non-Cacheable Safety Rules:**
   - Reject lookup/write if `pii_redacted=True`, `requested_refund_usd > 0`, or `reported_downtime_minutes > 0`.
   - Never cache any action other than `auto_resolve` (`issue_credit`, `escalate_tier2`, and `block_security` are always excluded).
   - Never cache decisions with `security_risk=True`, `budget_exceeded=True`, `approved_credit_usd > 0`, or detected PII/secret substrings.
3. **Per-Request Field Re-Binding:** Stored templates wipe `ticket_id = "CACHED_TEMPLATE"` and `extracted.invoice_id = None`. On cache hit, `ticket_id`, `account_tier`, `invoice_id`, and `policy_version` are re-bound from the incoming request.
4. **TTL Eviction:** Partitions evict entries older than `ttl_seconds` (`3600s` default) on lookup/store using an injectable monotonic clock for deterministic testing.
5. **Local Stemmed Unigram + Char 3/4-Gram Embedder (`0.88` threshold):** Uses `blake2b` hashing into a 2048-dim L2-normalized vector (zero external model download in sandbox/CI), with an optional `embed_fn` hook for live embedding APIs.

## Measured Results (`docs/data/benchmark_snapshot.json`)

On the 40-case benchmark (`POLICY_VERSION=2026.12`, `CACHE_SIMILARITY_THRESHOLD=0.88`):

| Case ID | Paraphrase Group | Account Tier | Cosine Similarity | Cost | Latency |
| --- | --- | --- | ---: | ---: | ---: |
| `SIMPLE-02` | `pwd_reset` | `starter` | `0.9077` | `$0.0000` | `0.507 ms` |
| `SIMPLE-04` | `invoice_pdf` | `pro` | `0.9612` | `$0.0000` | `1.057 ms` |
| `SIMPLE-06` | `billing_cycle` | `pro` | `0.9418` | `$0.0000` | `0.476 ms` |
| `SIMPLE-08` | `seat_limit_starter` | `starter` | `0.9431` | `$0.0000` | `0.587 ms` |
| `SIMPLE-10` | `payment_method_ent` | `enterprise` | `0.9388` | `$0.0000` | `0.495 ms` |

- **Cache Hit Rate:** `12.5%` (`5/40` — `100%` of eligible paraphrase pairs).
- **Cross-Tier Isolation Verified:** `SIMPLE-11` (`enterprise` seat-limit query with wording identical to `SIMPLE-07`) missed the `starter` partition (`cache_hit=False`).
- **Incremental Cost Impact:** Comparing `v1_routed_no_cache` (`$0.8474/1k`) to `v1_full_hardened` (`$0.8312/1k`) saves `$0.0162/1k` on this balanced eval set (and scales linearly with FAQ repetition in real production traffic, where repeat queries often represent 40–70% of volume).

## Threshold Tradeoff (`0.88` vs. `0.80`)

- `0.88` (`v1_full_hardened`): Captures all 5 paraphrase pairs while maintaining a wide safety margin above unrelated same-partition queries (max measured unrelated similarity `0.6168`).
- `0.80` (`v1_aggressive_budget`): Configured to illustrate the lower-threshold tradeoff; in higher-entropy traffic, lowering toward `0.80` increases false-positive paraphrase collisions across adjacent billing policies.

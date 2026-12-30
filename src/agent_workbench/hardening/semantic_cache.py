"""Policy-versioned, tier-scoped semantic cache with local char-ngram cosine embeddings."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agent_workbench.hardening.guardrails import redact_pii_and_secrets
from agent_workbench.models import PolicyAction, SupportTicket, TriageDecision

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "for",
        "with",
        "at",
        "by",
        "from",
        "our",
        "my",
        "we",
        "i",
        "you",
        "can",
        "do",
        "does",
        "how",
        "when",
        "where",
        "what",
        "hi",
        "team",
        "please",
        "today",
        "next",
        "last",
        "this",
        "that",
        "it",
        "they",
        "should",
        "would",
        "will",
        "file",
    }
)

_SUFFIXES: tuple[str, ...] = (
    "ations",
    "ation",
    "itions",
    "ition",
    "ments",
    "ment",
    "ings",
    "ing",
    "als",
    "al",
    "ers",
    "er",
    "ies",
    "es",
    "ed",
    "s",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _stem_token(tok: str) -> str:
    for suffix in _SUFFIXES:
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


class LocalCharNgramEmbedder:
    """Zero-download deterministic embedder using stemmed unigrams and char 3/4-grams."""

    def __init__(self, dim: int = 2048) -> None:
        self._dim = dim

    def embed(self, text: str) -> np.ndarray:
        norm = _NON_ALNUM_RE.sub(" ", text.lower())
        norm = _WHITESPACE_RE.sub(" ", norm).strip()
        vec = np.zeros(self._dim, dtype=np.float64)
        tokens = [
            _stem_token(tok) for tok in norm.split() if len(tok) > 1 and tok not in _STOPWORDS
        ]

        def _add_feature(feature: str, weight: float) -> None:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            hashed = int.from_bytes(digest, "big")
            idx = hashed % self._dim
            sign = 1.0 if (hashed >> 63) == 0 else -1.0
            vec[idx] += sign * weight

        for tok in tokens:
            _add_feature(f"w:{tok}", 2.5)

        joined = " ".join(tokens)
        padded = f" {joined} "
        for n in (3, 4):
            for i in range(max(0, len(padded) - n + 1)):
                _add_feature(f"c{n}:{padded[i : i + n]}", 1.0)

        norm_val = float(np.linalg.norm(vec))
        return vec / norm_val if norm_val > 0.0 else vec


class CacheLookupResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hit: bool
    similarity: float = Field(ge=0.0, le=1.0)
    decision: TriageDecision | None = None
    source_ticket_id: str | None = None
    latency_ms: float = Field(ge=0.0)
    partition_key: str


@dataclass
class _CacheEntry:
    vector: np.ndarray
    decision_template: TriageDecision
    source_ticket_id: str
    created_at: float


class SemanticCache:
    """Partitioned semantic cache isolated by (policy_version, account_tier, intent_namespace)."""

    def __init__(
        self,
        similarity_threshold: float = 0.88,
        ttl_seconds: float = 3600.0,
        embed_fn: Callable[[str], np.ndarray] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._default_embedder = LocalCharNgramEmbedder()
        self._embed_fn = embed_fn or self._default_embedder.embed
        self._clock = clock
        self._partitions: dict[tuple[str, str, str], list[_CacheEntry]] = {}

    @staticmethod
    def _partition_tuple(ticket: SupportTicket, policy_version: str) -> tuple[str, str, str]:
        return (policy_version, ticket.account_tier.value, ticket.intent_namespace)

    @staticmethod
    def _format_partition(partition: tuple[str, str, str]) -> str:
        return "|".join(partition)

    @staticmethod
    def _ticket_text(ticket: SupportTicket) -> str:
        return f"{ticket.subject} {ticket.body}"

    def _evict_expired(self, partition: tuple[str, str, str], now: float) -> None:
        entries = self._partitions.get(partition)
        if not entries:
            return
        self._partitions[partition] = [
            entry for entry in entries if (now - entry.created_at) < self._ttl_seconds
        ]

    @staticmethod
    def is_ticket_cache_eligible(ticket: SupportTicket, pii_redacted: bool = False) -> bool:
        if pii_redacted:
            return False
        if ticket.requested_refund_usd is not None and ticket.requested_refund_usd > 0.0:
            return False
        return ticket.reported_downtime_minutes <= 0

    def is_decision_cacheable(
        self,
        ticket: SupportTicket,
        decision: TriageDecision,
        pii_redacted: bool = False,
    ) -> bool:
        if not self.is_ticket_cache_eligible(ticket, pii_redacted=pii_redacted):
            return False
        if decision.action != PolicyAction.AUTO_RESOLVE:
            return False
        if decision.security_risk or decision.budget_exceeded:
            return False
        if decision.extracted.approved_credit_usd > 0.0:
            return False
        _, resp_pii = redact_pii_and_secrets(decision.customer_response)
        _, rat_pii = redact_pii_and_secrets(decision.rationale)
        return not (resp_pii or rat_pii)

    def lookup(
        self,
        ticket: SupportTicket,
        policy_version: str,
        pii_redacted: bool = False,
    ) -> CacheLookupResult:
        start = time.perf_counter()
        partition = self._partition_tuple(ticket, policy_version)
        partition_key = self._format_partition(partition)

        if not self.is_ticket_cache_eligible(ticket, pii_redacted=pii_redacted):
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return CacheLookupResult(
                hit=False,
                similarity=0.0,
                latency_ms=latency_ms,
                partition_key=partition_key,
            )

        now = self._clock()
        self._evict_expired(partition, now)
        entries = self._partitions.get(partition, [])
        if not entries:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return CacheLookupResult(
                hit=False,
                similarity=0.0,
                latency_ms=latency_ms,
                partition_key=partition_key,
            )

        query_vec = self._embed_fn(self._ticket_text(ticket))
        best_sim = 0.0
        best_entry: _CacheEntry | None = None
        for entry in entries:
            raw_sim = float(np.dot(query_vec, entry.vector))
            sim = max(0.0, min(1.0, raw_sim))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        best_sim = round(best_sim, 4)
        if best_entry is not None and best_sim >= self._threshold:
            cloned_extracted = best_entry.decision_template.extracted.model_copy(
                update={
                    "invoice_id": ticket.invoice_id,
                    "account_tier": ticket.account_tier,
                }
            )
            rebound = best_entry.decision_template.model_copy(
                update={
                    "ticket_id": ticket.ticket_id,
                    "extracted": cloned_extracted,
                    "policy_version": policy_version,
                }
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return CacheLookupResult(
                hit=True,
                similarity=best_sim,
                decision=rebound,
                source_ticket_id=best_entry.source_ticket_id,
                latency_ms=latency_ms,
                partition_key=partition_key,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return CacheLookupResult(
            hit=False,
            similarity=best_sim,
            latency_ms=latency_ms,
            partition_key=partition_key,
        )

    def store(
        self,
        ticket: SupportTicket,
        decision: TriageDecision,
        policy_version: str,
        pii_redacted: bool = False,
    ) -> bool:
        if not self.is_decision_cacheable(ticket, decision, pii_redacted=pii_redacted):
            return False

        partition = self._partition_tuple(ticket, policy_version)
        now = self._clock()
        self._evict_expired(partition, now)

        # Strip account/invoice metadata before persisting template in cache.
        sanitized_extracted = decision.extracted.model_copy(
            update={"invoice_id": None, "account_tier": ticket.account_tier}
        )
        template = decision.model_copy(
            update={
                "ticket_id": "CACHED_TEMPLATE",
                "extracted": sanitized_extracted,
                "policy_version": policy_version,
            }
        )
        vec = self._embed_fn(self._ticket_text(ticket))
        self._partitions.setdefault(partition, []).append(
            _CacheEntry(
                vector=vec,
                decision_template=template,
                source_ticket_id=ticket.ticket_id,
                created_at=now,
            )
        )
        return True

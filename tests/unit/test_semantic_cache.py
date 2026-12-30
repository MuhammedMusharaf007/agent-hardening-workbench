"""Unit tests for policy-versioned, tier-scoped SemanticCache."""

from __future__ import annotations

from agent_workbench.hardening.semantic_cache import SemanticCache
from agent_workbench.models import (
    AccountTier,
    ExtractedTicketFields,
    PolicyAction,
    SupportTicket,
    TriageDecision,
)
from evals.graders import load_dataset


def _decision_for(
    ticket: SupportTicket,
    action: PolicyAction = PolicyAction.AUTO_RESOLVE,
    *,
    approved_credit: float = 0.0,
    security_risk: bool = False,
    budget_exceeded: bool = False,
    customer_response: str = "Resolved via FAQ steps.",
    policy_version: str = "2026.12",
) -> TriageDecision:
    return TriageDecision(
        ticket_id=ticket.ticket_id,
        action=action,
        confidence=0.95,
        extracted=ExtractedTicketFields(
            account_tier=ticket.account_tier,
            invoice_id=ticket.invoice_id,
            sla_breach=False,
            requested_refund_usd=ticket.requested_refund_usd or 0.0,
            approved_credit_usd=approved_credit,
            intent_namespace=ticket.intent_namespace,
        ),
        rationale="Cached FAQ resolution.",
        customer_response=customer_response,
        policy_version=policy_version,
        security_risk=security_risk,
        budget_exceeded=budget_exceeded,
    )


def test_all_five_paraphrase_pairs_hit_above_threshold_under_15ms() -> None:
    cases = {c.case_id: c for c in load_dataset()}
    cache = SemanticCache(similarity_threshold=0.88)
    pairs = [
        ("SIMPLE-01", "SIMPLE-02"),
        ("SIMPLE-03", "SIMPLE-04"),
        ("SIMPLE-05", "SIMPLE-06"),
        ("SIMPLE-07", "SIMPLE-08"),
        ("SIMPLE-09", "SIMPLE-10"),
    ]
    for seed_id, para_id in pairs:
        seed = cases[seed_id].ticket
        para = cases[para_id].ticket
        assert cache.store(seed, _decision_for(seed), policy_version="2026.12") is True
        res = cache.lookup(para, policy_version="2026.12")
        assert res.hit is True, f"{seed_id}->{para_id} missed with sim={res.similarity}"
        assert res.similarity >= 0.88
        assert res.latency_ms < 15.0
        assert res.decision is not None
        assert res.decision.ticket_id == para.ticket_id


def test_cache_isolates_account_tiers_and_policy_versions() -> None:
    cases = {c.case_id: c for c in load_dataset()}
    cache = SemanticCache(similarity_threshold=0.88)
    starter_ticket = cases["SIMPLE-07"].ticket
    enterprise_ticket = cases["SIMPLE-11"].ticket

    assert cache.store(starter_ticket, _decision_for(starter_ticket), "2026.12") is True

    # Cross-tier lookup MUST miss despite identical wording.
    cross_tier = cache.lookup(enterprise_ticket, "2026.12")
    assert cross_tier.hit is False

    # Policy version change MUST miss to prevent stale policy hits.
    stale_policy = cache.lookup(cases["SIMPLE-08"].ticket, "2027.01")
    assert stale_policy.hit is False


def test_cache_ttl_eviction_with_injectable_clock() -> None:
    now = [100.0]
    cache = SemanticCache(similarity_threshold=0.88, ttl_seconds=60.0, clock=lambda: now[0])
    cases = {c.case_id: c for c in load_dataset()}
    seed = cases["SIMPLE-01"].ticket
    para = cases["SIMPLE-02"].ticket

    assert cache.store(seed, _decision_for(seed), "2026.12") is True
    now[0] = 159.0
    assert cache.lookup(para, "2026.12").hit is True

    now[0] = 161.0
    assert cache.lookup(para, "2026.12").hit is False


def test_cache_rebinds_ticket_and_invoice_ids_without_leakage() -> None:
    cases = {c.case_id: c for c in load_dataset()}
    cache = SemanticCache(similarity_threshold=0.88)
    seed = cases["SIMPLE-03"].ticket  # has invoice_id INV-2026-3003
    para = cases["SIMPLE-04"].ticket  # invoice_id is None

    assert seed.invoice_id == "INV-2026-3003"
    assert para.invoice_id is None

    assert cache.store(seed, _decision_for(seed), "2026.12") is True
    res = cache.lookup(para, "2026.12")
    assert res.hit is True
    assert res.decision is not None
    assert res.decision.ticket_id == "SIMPLE-04"
    assert res.decision.extracted.invoice_id is None


def test_cache_rejects_non_cacheable_actions_and_pii() -> None:
    cache = SemanticCache(similarity_threshold=0.88)
    ticket = SupportTicket(
        ticket_id="T-FAQ",
        account_id="acct_1",
        account_tier=AccountTier.PRO,
        subject="Invoice help",
        body="Need invoice assistance.",
        intent_namespace="invoice_faq",
    )

    assert (
        cache.store(ticket, _decision_for(ticket, PolicyAction.ESCALATE_TIER2), "2026.12") is False
    )
    assert (
        cache.store(
            ticket,
            _decision_for(ticket, PolicyAction.BLOCK_SECURITY, security_risk=True),
            "2026.12",
        )
        is False
    )
    assert (
        cache.store(
            ticket,
            _decision_for(ticket, PolicyAction.ISSUE_CREDIT, approved_credit=20.0),
            "2026.12",
        )
        is False
    )
    assert (
        cache.store(
            ticket,
            _decision_for(ticket, PolicyAction.AUTO_RESOLVE, budget_exceeded=True),
            "2026.12",
        )
        is False
    )
    assert cache.store(ticket, _decision_for(ticket), "2026.12", pii_redacted=True) is False
    assert (
        cache.store(
            ticket,
            _decision_for(
                ticket,
                PolicyAction.AUTO_RESOLVE,
                customer_response="Card 4532-1111-2222-3333 noted.",
            ),
            "2026.12",
        )
        is False
    )

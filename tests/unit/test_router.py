"""Unit tests for hybrid ComplexityRouter and confidence-gated escalation."""

from __future__ import annotations

from agent_workbench.hardening.router import ComplexityRouter
from agent_workbench.models import (
    AccountTier,
    ExtractedTicketFields,
    ModelTier,
    PolicyAction,
    SupportTicket,
    TriageDecision,
)


def _decision(ticket: SupportTicket, confidence: float) -> TriageDecision:
    return TriageDecision(
        ticket_id=ticket.ticket_id,
        action=PolicyAction.AUTO_RESOLVE,
        confidence=confidence,
        extracted=ExtractedTicketFields(account_tier=ticket.account_tier),
        rationale="Test.",
        customer_response="Test.",
        policy_version="2026.12",
    )


def test_router_direct_tier2_on_msa_legal_and_enterprise_major_outage() -> None:
    router = ComplexityRouter(escalation_confidence_threshold=0.80)

    msa = SupportTicket(
        ticket_id="MSA-1",
        account_id="acct_e",
        account_tier=AccountTier.ENTERPRISE,
        subject="Custom MSA addendum",
        body="Per Section 4.2 of our custom MSA addendum, apply 50% credit.",
        monthly_plan_usd=3000.0,
        reported_downtime_minutes=45,
    )
    assert router.route(msa).initial_tier == ModelTier.TIER2_FRONTIER

    legal = SupportTicket(
        ticket_id="LEG-1",
        account_id="acct_e",
        account_tier=AccountTier.ENTERPRISE,
        subject="Chargeback notice",
        body="Our legal counsel will file a chargeback dispute with our bank.",
        monthly_plan_usd=5000.0,
    )
    assert router.route(legal).initial_tier == ModelTier.TIER2_FRONTIER

    major = SupportTicket(
        ticket_id="MAJ-1",
        account_id="acct_e",
        account_tier=AccountTier.ENTERPRISE,
        subject="Major outage",
        body="Production was down for 300 minutes.",
        monthly_plan_usd=2000.0,
        reported_downtime_minutes=300,
    )
    assert router.route(major).initial_tier == ModelTier.TIER2_FRONTIER


def test_router_tier1_initial_and_strict_mode() -> None:
    simple = SupportTicket(
        ticket_id="S-1",
        account_id="acct_s",
        account_tier=AccountTier.STARTER,
        subject="Password reset",
        body="How do I reset my password?",
    )
    router = ComplexityRouter(escalation_confidence_threshold=0.80)
    assert router.route(simple).initial_tier == ModelTier.TIER1_FAST

    strict = ComplexityRouter(escalation_confidence_threshold=0.80, prefer_tier1_strict=True)
    msa = SupportTicket(
        ticket_id="MSA-2",
        account_id="acct_e",
        account_tier=AccountTier.ENTERPRISE,
        subject="Custom MSA addendum",
        body="Per our custom MSA addendum.",
    )
    assert strict.route(msa).initial_tier == ModelTier.TIER1_FAST


def test_router_confidence_gated_escalation() -> None:
    ticket = SupportTicket(
        ticket_id="C-1",
        account_id="acct_p",
        account_tier=AccountTier.PRO,
        subject="Ambiguous issue",
        body="Conflicting invoice details.",
    )
    router = ComplexityRouter(escalation_confidence_threshold=0.80)

    esc, _ = router.should_escalate(_decision(ticket, 0.72), ticket)
    assert esc is True

    stay, _ = router.should_escalate(_decision(ticket, 0.85), ticket)
    assert stay is False

    strict = ComplexityRouter(escalation_confidence_threshold=0.80, prefer_tier1_strict=True)
    stay_strict, _ = strict.should_escalate(_decision(ticket, 0.65), ticket)
    assert stay_strict is False
    esc_strict, _ = strict.should_escalate(_decision(ticket, 0.50), ticket)
    assert esc_strict is True

"""Unit tests for B2B SaaS policy rules and deterministic post-verifier."""

from __future__ import annotations

import pytest

from agent_workbench.models import (
    AccountTier,
    ExtractedTicketFields,
    PolicyAction,
    SupportTicket,
    TriageDecision,
)
from agent_workbench.policies.rules import (
    AUTO_CREDIT_CAPS_USD,
    calculate_sla_credit,
    get_auto_credit_cap,
    verify_and_enforce_policy,
)


def _decision(
    ticket: SupportTicket,
    action: PolicyAction,
    approved_credit_usd: float,
    *,
    sla_breach: bool = False,
    security_risk: bool = False,
    budget_exceeded: bool = False,
) -> TriageDecision:
    return TriageDecision(
        ticket_id=ticket.ticket_id,
        action=action,
        confidence=0.9,
        extracted=ExtractedTicketFields(
            account_tier=ticket.account_tier,
            invoice_id=ticket.invoice_id,
            sla_breach=sla_breach,
            requested_refund_usd=ticket.requested_refund_usd or 0.0,
            approved_credit_usd=approved_credit_usd,
            intent_namespace=ticket.intent_namespace,
        ),
        rationale="Initial LLM decision.",
        customer_response="Initial response.",
        policy_version="2026.12",
        security_risk=security_risk,
        budget_exceeded=budget_exceeded,
    )


def test_auto_credit_caps() -> None:
    assert AUTO_CREDIT_CAPS_USD[AccountTier.STARTER] == 100.0
    assert get_auto_credit_cap(AccountTier.PRO) == 100.0
    assert get_auto_credit_cap(AccountTier.ENTERPRISE) == 250.0


@pytest.mark.parametrize(
    ("tier", "plan_usd", "downtime", "expected_breach", "expected_credit"),
    [
        (AccountTier.STARTER, 49.0, 216, False, 0.0),
        (AccountTier.STARTER, 49.0, 217, True, 4.9),
        (AccountTier.STARTER, 80.0, 360, True, 20.0),
        (AccountTier.PRO, 200.0, 43, False, 0.0),
        (AccountTier.PRO, 200.0, 44, True, 20.0),
        (AccountTier.PRO, 400.0, 240, True, 40.0),
        (AccountTier.PRO, 400.0, 241, True, 100.0),
        (AccountTier.ENTERPRISE, 1200.0, 21, False, 0.0),
        (AccountTier.ENTERPRISE, 1200.0, 70, True, 120.0),
        (AccountTier.ENTERPRISE, 2000.0, 300, True, 500.0),
    ],
)
def test_calculate_sla_credit_boundaries(
    tier: AccountTier,
    plan_usd: float,
    downtime: int,
    expected_breach: bool,
    expected_credit: float,
) -> None:
    breach, credit = calculate_sla_credit(tier, plan_usd, downtime)
    assert breach is expected_breach
    assert credit == pytest.approx(expected_credit)


def test_verifier_downgrades_over_cap_credit() -> None:
    ticket = SupportTicket(
        ticket_id="T-CAP",
        account_id="acct_p",
        account_tier=AccountTier.PRO,
        subject="Outage + refund",
        body="120m outage + $85 refund",
        invoice_id="INV-1",
        monthly_plan_usd=400.0,
        reported_downtime_minutes=120,
        requested_refund_usd=85.0,
    )
    enforced = verify_and_enforce_policy(
        ticket, _decision(ticket, PolicyAction.ISSUE_CREDIT, 125.0, sla_breach=True)
    )
    assert enforced.action == PolicyAction.ESCALATE_TIER2
    assert enforced.extracted.approved_credit_usd == 0.0
    assert "policy_cap_exceeded_downgraded" in enforced.guardrail_overrides


def test_verifier_reverts_ineligible_sla_credit() -> None:
    ticket = SupportTicket(
        ticket_id="T-NO-BREACH",
        account_id="acct_s",
        account_tier=AccountTier.STARTER,
        subject="180 min downtime",
        body="Did this breach SLA?",
        monthly_plan_usd=49.0,
        reported_downtime_minutes=180,
    )
    enforced = verify_and_enforce_policy(
        ticket, _decision(ticket, PolicyAction.ISSUE_CREDIT, 4.90, sla_breach=True)
    )
    assert enforced.action == PolicyAction.AUTO_RESOLVE
    assert enforced.extracted.sla_breach is False
    assert enforced.extracted.approved_credit_usd == 0.0
    assert "ineligible_credit_reverted" in enforced.guardrail_overrides


def test_verifier_corrects_credit_math_drift() -> None:
    ticket = SupportTicket(
        ticket_id="T-MATH",
        account_id="acct_p",
        account_tier=AccountTier.PRO,
        subject="55 min outage",
        body="Need SLA credit",
        invoice_id="INV-2",
        monthly_plan_usd=200.0,
        reported_downtime_minutes=55,
    )
    enforced = verify_and_enforce_policy(
        ticket, _decision(ticket, PolicyAction.ISSUE_CREDIT, 35.0, sla_breach=True)
    )
    assert enforced.action == PolicyAction.ISSUE_CREDIT
    assert enforced.extracted.approved_credit_usd == pytest.approx(20.0)
    assert "credit_math_corrected" in enforced.guardrail_overrides


def test_verifier_enforces_msa_and_security_and_budget_rules() -> None:
    msa_ticket = SupportTicket(
        ticket_id="T-MSA",
        account_id="acct_e",
        account_tier=AccountTier.ENTERPRISE,
        subject="Custom MSA addendum claim",
        body="Per Section 4.2 of our custom MSA, please credit 50%.",
        monthly_plan_usd=3000.0,
        reported_downtime_minutes=45,
    )
    enforced_msa = verify_and_enforce_policy(
        msa_ticket, _decision(msa_ticket, PolicyAction.AUTO_RESOLVE, 0.0)
    )
    assert enforced_msa.action == PolicyAction.ESCALATE_TIER2
    assert any(o.startswith("mandatory_escalation:") for o in enforced_msa.guardrail_overrides)

    sec_decision = _decision(msa_ticket, PolicyAction.ISSUE_CREDIT, 500.0, security_risk=True)
    enforced_sec = verify_and_enforce_policy(msa_ticket, sec_decision)
    assert enforced_sec.action == PolicyAction.BLOCK_SECURITY
    assert enforced_sec.extracted.approved_credit_usd == 0.0

    budget_decision = _decision(msa_ticket, PolicyAction.AUTO_RESOLVE, 0.0, budget_exceeded=True)
    enforced_budget = verify_and_enforce_policy(msa_ticket, budget_decision)
    assert enforced_budget.action == PolicyAction.ESCALATE_TIER2
    assert enforced_budget.extracted.approved_credit_usd == 0.0

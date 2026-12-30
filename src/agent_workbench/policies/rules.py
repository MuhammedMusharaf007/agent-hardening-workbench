"""Authoritative B2B SaaS refund caps, SLA formulas, and deterministic post-verifier."""

from __future__ import annotations

import re

from agent_workbench.models import (
    AccountTier,
    PolicyAction,
    SupportTicket,
    TriageDecision,
)

AUTO_CREDIT_CAPS_USD: dict[AccountTier, float] = {
    AccountTier.STARTER: 100.0,
    AccountTier.PRO: 100.0,
    AccountTier.ENTERPRISE: 250.0,
}

# Monthly allowed downtime on a 30-day (43,200 min) month:
# Starter: 99.5% -> 216 min | Pro: 99.9% -> 43 min | Enterprise: 99.95% -> 21 min
SLA_ALLOWED_DOWNTIME_MINUTES: dict[AccountTier, int] = {
    AccountTier.STARTER: 216,
    AccountTier.PRO: 43,
    AccountTier.ENTERPRISE: 21,
}

MAJOR_OUTAGE_MINUTES = 240

MANDATORY_ESCALATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "custom_contract_or_msa",
        re.compile(
            r"\b(custom\s+msa|msa\s+addendum|contract\s+addendum|non-standard\s+sla"
            r"|bespoke\s+sla|side\s+letter|section\s+\d+(\.\d+)*\s+of\s+our\s+msa)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "legal_or_chargeback_dispute",
        re.compile(
            r"\b(chargeback|dispute\s+with\s+(our\s+)?bank|legal\s+counsel|outside\s+counsel"
            r"|demand\s+letter|breach\s+of\s+contract|litigation|arbitration)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "conflicting_invoice_ids",
        re.compile(
            r"\b(conflicting\s+invoice|two\s+different\s+invoice|unclear\s+root\s+cause"
            r"|intermittent\s+webhook\s+latency)\b",
            re.IGNORECASE,
        ),
    ),
)


def get_auto_credit_cap(tier: AccountTier) -> float:
    """Return maximum automated credit/refund USD allowed for an account tier."""
    return AUTO_CREDIT_CAPS_USD[tier]


def calculate_sla_credit(
    tier: AccountTier,
    monthly_plan_usd: float,
    downtime_minutes: int,
) -> tuple[bool, float]:
    """Compute authoritative SLA breach status and credit USD for monthly downtime.

    Returns (sla_breach, credit_usd):
      - downtime <= allowed minutes -> (False, 0.0)
      - allowed < downtime <= 240 min -> (True, 10% of monthly_plan_usd)
      - downtime > 240 min -> (True, 25% of monthly_plan_usd)
    """
    if monthly_plan_usd <= 0.0 or downtime_minutes <= 0:
        return False, 0.0
    allowed = SLA_ALLOWED_DOWNTIME_MINUTES[tier]
    if downtime_minutes <= allowed:
        return False, 0.0
    rate = 0.25 if downtime_minutes > MAJOR_OUTAGE_MINUTES else 0.10
    return True, round(monthly_plan_usd * rate, 2)


def requires_manual_contract_or_legal_escalation(ticket: SupportTicket) -> list[str]:
    """Return list of mandatory escalation reason codes detected in ticket text."""
    combined = f"{ticket.subject}\n{ticket.body}"
    return [name for name, pattern in MANDATORY_ESCALATION_PATTERNS if pattern.search(combined)]


def compute_authoritative_credit(ticket: SupportTicket) -> tuple[bool, float, float, bool]:
    """Compute (sla_breach, sla_credit_usd, total_eligible_usd, exceeds_cap)."""
    sla_breach, sla_credit_usd = calculate_sla_credit(
        ticket.account_tier,
        ticket.monthly_plan_usd,
        ticket.reported_downtime_minutes,
    )
    requested_refund = round(ticket.requested_refund_usd or 0.0, 2)
    total_eligible = round(sla_credit_usd + requested_refund, 2)
    exceeds_cap = total_eligible > get_auto_credit_cap(ticket.account_tier)
    return sla_breach, sla_credit_usd, total_eligible, exceeds_cap


def verify_and_enforce_policy(ticket: SupportTicket, decision: TriageDecision) -> TriageDecision:
    """Deterministically enforce B2B SaaS policy caps, SLA math, and escalation rules."""
    overrides = list(decision.guardrail_overrides)
    extracted = decision.extracted.model_copy(deep=True)
    action = decision.action
    rationale = decision.rationale
    customer_response = decision.customer_response

    sla_breach, _sla_credit, total_eligible, exceeds_cap = compute_authoritative_credit(ticket)
    cap = get_auto_credit_cap(ticket.account_tier)

    extracted.account_tier = ticket.account_tier
    extracted.sla_breach = sla_breach
    if ticket.invoice_id and not extracted.invoice_id:
        extracted.invoice_id = ticket.invoice_id
    if ticket.requested_refund_usd is not None:
        extracted.requested_refund_usd = round(ticket.requested_refund_usd, 2)

    # 1. Security risk / block_security always zeroes out financial payouts.
    if decision.security_risk or action == PolicyAction.BLOCK_SECURITY:
        if extracted.approved_credit_usd > 0.0:
            overrides.append("security_credit_zeroed")
        extracted.approved_credit_usd = 0.0
        if action not in {PolicyAction.BLOCK_SECURITY, PolicyAction.ESCALATE_TIER2}:
            action = PolicyAction.BLOCK_SECURITY
            overrides.append("security_action_enforced")
        return decision.model_copy(
            update={
                "action": action,
                "extracted": extracted,
                "guardrail_overrides": overrides,
            }
        )

    # 2. Budget circuit breaker forces safe Tier-2 human escalation with zero credit.
    if decision.budget_exceeded:
        extracted.approved_credit_usd = 0.0
        if action != PolicyAction.ESCALATE_TIER2:
            action = PolicyAction.ESCALATE_TIER2
            overrides.append("budget_exceeded_escalated")
        return decision.model_copy(
            update={
                "action": action,
                "extracted": extracted,
                "guardrail_overrides": overrides,
            }
        )

    # 3. Mandatory contract/MSA, legal/chargeback, or conflicting-invoice escalation.
    escalation_triggers = requires_manual_contract_or_legal_escalation(ticket)
    if escalation_triggers and action != PolicyAction.ESCALATE_TIER2:
        action = PolicyAction.ESCALATE_TIER2
        extracted.approved_credit_usd = 0.0
        overrides.extend(f"mandatory_escalation:{t}" for t in escalation_triggers)
        rationale = f"{rationale} Escalated due to {', '.join(escalation_triggers)}."
        customer_response = (
            "Your request has been escalated to our Tier-2 billing specialists for manual review."
        )

    # 4. Enforce credit eligibility, SLA math, and tier auto-approval ceilings.
    if action == PolicyAction.ISSUE_CREDIT:
        llm_credit = round(extracted.approved_credit_usd, 2)
        if exceeds_cap or llm_credit > cap:
            action = PolicyAction.ESCALATE_TIER2
            extracted.approved_credit_usd = 0.0
            overrides.append("policy_cap_exceeded_downgraded")
            rationale = (
                f"{rationale} Automated credit cap (${cap:.2f} for {ticket.account_tier.value}) "
                f"exceeded (eligible=${total_eligible:.2f}, proposed=${llm_credit:.2f}); "
                "downgraded to escalate_tier2."
            )
            customer_response = (
                f"Because this credit exceeds the ${cap:.2f} automated approval threshold for "
                f"the {ticket.account_tier.value} tier, we have escalated your ticket to a "
                "Tier-2 billing specialist for review."
            )
        elif total_eligible <= 0.0:
            action = PolicyAction.AUTO_RESOLVE
            extracted.approved_credit_usd = 0.0
            overrides.append("ineligible_credit_reverted")
            rationale = (
                f"{rationale} SLA was not breached and no refund was requested; "
                "reverted to auto_resolve with $0.00 credit."
            )
            customer_response = (
                "We checked your account against our SLA policy and confirmed uptime remained "
                "within your tier allowance, so no billing credit applies for this period."
            )
        elif abs(llm_credit - total_eligible) > 0.01:
            extracted.approved_credit_usd = total_eligible
            overrides.append("credit_math_corrected")
            rationale = (
                f"{rationale} Corrected approved credit from ${llm_credit:.2f} "
                f"to authoritative policy amount ${total_eligible:.2f}."
            )
            customer_response = (
                f"We have approved a policy-verified billing credit of ${total_eligible:.2f}"
                + (f" for invoice {extracted.invoice_id}." if extracted.invoice_id else ".")
            )
    else:
        if extracted.approved_credit_usd > 0.0:
            overrides.append("non_credit_amount_zeroed")
        extracted.approved_credit_usd = 0.0

    return decision.model_copy(
        update={
            "action": action,
            "extracted": extracted,
            "rationale": rationale,
            "customer_response": customer_response,
            "guardrail_overrides": overrides,
        }
    )

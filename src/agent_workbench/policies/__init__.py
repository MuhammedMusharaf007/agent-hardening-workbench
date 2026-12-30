"""Authoritative B2B SaaS billing and SLA policy engine."""

from agent_workbench.policies.rules import (
    AUTO_CREDIT_CAPS_USD,
    MAJOR_OUTAGE_MINUTES,
    SLA_ALLOWED_DOWNTIME_MINUTES,
    calculate_sla_credit,
    compute_authoritative_credit,
    get_auto_credit_cap,
    requires_manual_contract_or_legal_escalation,
    verify_and_enforce_policy,
)

__all__ = [
    "AUTO_CREDIT_CAPS_USD",
    "MAJOR_OUTAGE_MINUTES",
    "SLA_ALLOWED_DOWNTIME_MINUTES",
    "calculate_sla_credit",
    "compute_authoritative_credit",
    "get_auto_credit_cap",
    "requires_manual_contract_or_legal_escalation",
    "verify_and_enforce_policy",
]

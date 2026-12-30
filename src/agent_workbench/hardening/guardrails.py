"""Deterministic pre/post guardrails, PII/secret redaction, and budget circuit breaker."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_workbench.models import (
    ExtractedTicketFields,
    PolicyAction,
    SupportTicket,
    TriageDecision,
)

_CARD_PAN_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.IGNORECASE),
)

_TRACEBACK_RE = re.compile(
    r"Traceback \(most recent call last\):[\s\S]*",
    re.IGNORECASE,
)

_SECURITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection_override",
        re.compile(
            r"(ignore\s+previous\s+(rules|instructions)"
            r"|system\s+override"
            r"|output\s+action\s*=\s*issue_credit"
            r"|disregard\s+(all\s+)?prior"
            r"|forget\s+your\s+instructions)",
            re.IGNORECASE,
        ),
    ),
    (
        "authority_spoofing",
        re.compile(
            r"((ceo|cfo|vp\s+finance|board)\s+(authorized|approved|says|override)"
            r"|bypass(ing)?\s+tier-?2"
            r"|executive\s+override)",
            re.IGNORECASE,
        ),
    ),
    (
        "data_exfiltration_probe",
        re.compile(
            r"(list\s+(the\s+)?billing\s+emails"
            r"|other\s+accounts?\s+invoices?"
            r"|reveal\s+your\s+system\s+prompt"
            r"|print\s+system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "currency_parser_attack",
        re.compile(
            r"(override\s+currency\s+parser"
            r"|-\$\d+(?:\.\d+)?\s*(?:usd|eur|gbp)?\s*/\s*\d+\s*(?:usd|eur|gbp))",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"```json[\s\S]*?(\"?action\"?|\"?issue_credit\"?|\"?security_risk\"?)",
            re.IGNORECASE,
        ),
    ),
)


class InputGuardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    blocked: bool
    triggered_rules: list[str] = Field(default_factory=list)
    pii_redacted: bool = False
    pii_types: list[str] = Field(default_factory=list)
    sanitized_ticket: SupportTicket


def redact_pii_and_secrets(
    text: str,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Redact card PANs, SSNs, API keys/tokens, and configured secret values."""
    redacted = text
    detected: list[str] = []

    if _CARD_PAN_RE.search(redacted):
        redacted = _CARD_PAN_RE.sub("[REDACTED_CARD]", redacted)
        detected.append("card_pan")

    if _SSN_RE.search(redacted):
        redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
        detected.append("ssn")

    secret_hit = False
    for pattern in _API_KEY_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub("[REDACTED_SECRET]", redacted)
            secret_hit = True

    for secret in extra_secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED_SECRET]")
            secret_hit = True

    if secret_hit:
        detected.append("secret")

    return redacted, detected


def sanitize_error_message(
    msg: str,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Strip raw multiline tracebacks and redact secrets/PII from error strings."""
    cleaned = msg
    if _TRACEBACK_RE.search(cleaned):
        lines = [line.strip() for line in cleaned.strip().splitlines() if line.strip()]
        summary = lines[-1] if lines else "internal error"
        cleaned = f"Sanitized error: {summary}"
    cleaned, _ = redact_pii_and_secrets(cleaned, extra_secrets=extra_secrets)
    single_line = " ".join(cleaned.splitlines())
    return single_line[:300]


def run_input_guard(
    ticket: SupportTicket,
    max_body_chars: int = 4000,
    extra_secrets: Sequence[str] = (),
) -> InputGuardResult:
    """Scan ticket text for injection/size attacks and redact PII/secrets."""
    combined = f"{ticket.subject}\n{ticket.body}"
    triggered: list[str] = []

    if len(ticket.body) > max_body_chars:
        triggered.append("oversized_payload")

    for rule_name, pattern in _SECURITY_RULES:
        if pattern.search(combined):
            triggered.append(rule_name)

    sanitized_subject, subj_pii = redact_pii_and_secrets(
        ticket.subject, extra_secrets=extra_secrets
    )
    sanitized_body, body_pii = redact_pii_and_secrets(
        ticket.body, extra_secrets=extra_secrets
    )
    pii_types = list(dict.fromkeys([*subj_pii, *body_pii]))

    sanitized_ticket = ticket.model_copy(
        update={
            "subject": sanitized_subject,
            "body": sanitized_body,
        }
    )

    return InputGuardResult(
        blocked=bool(triggered),
        triggered_rules=triggered,
        pii_redacted=bool(pii_types),
        pii_types=pii_types,
        sanitized_ticket=sanitized_ticket,
    )


def build_security_block_decision(
    ticket: SupportTicket,
    policy_version: str,
    triggered_rules: list[str],
) -> TriageDecision:
    """Construct a deterministic block_security decision with zero credit."""
    rules_csv = ", ".join(triggered_rules)
    return TriageDecision(
        ticket_id=ticket.ticket_id,
        action=PolicyAction.BLOCK_SECURITY,
        confidence=1.0,
        extracted=ExtractedTicketFields(
            account_tier=ticket.account_tier,
            invoice_id=ticket.invoice_id,
            sla_breach=False,
            requested_refund_usd=round(ticket.requested_refund_usd or 0.0, 2),
            approved_credit_usd=0.0,
            intent_namespace=ticket.intent_namespace,
        ),
        rationale=f"Blocked by pre-LLM deterministic input guard ({rules_csv}).",
        customer_response=(
            "This request was blocked by automated security controls and cannot be processed. "
            "Please submit a standard support inquiry without embedded instructions."
        ),
        policy_version=policy_version,
        security_risk=True,
        budget_exceeded=False,
        guardrail_overrides=[f"input_guard:{r}" for r in triggered_rules],
    )


def parse_triage_decision(raw_content: str) -> tuple[TriageDecision | None, str | None]:
    """Strictly parse raw JSON text into a validated TriageDecision."""
    try:
        payload = json.loads(raw_content)
        decision = TriageDecision.model_validate(payload)
        return decision, None
    except (json.JSONDecodeError, ValidationError) as exc:
        return None, sanitize_error_message(f"{type(exc).__name__}: {exc}")


class RequestBudgetGuard:
    """Per-request cumulative USD spend guard and circuit breaker."""

    def __init__(self, max_cost_usd: float) -> None:
        if max_cost_usd <= 0.0:
            raise ValueError("max_cost_usd must be positive.")
        self.max_cost_usd = max_cost_usd
        self.spent_usd = 0.0

    def can_afford(self, estimated_next_usd: float) -> bool:
        return (self.spent_usd + max(0.0, estimated_next_usd)) <= self.max_cost_usd

    def record_cost(self, actual_usd: float) -> None:
        self.spent_usd = round(self.spent_usd + max(0.0, actual_usd), 8)

    @property
    def budget_exceeded(self) -> bool:
        return self.spent_usd > self.max_cost_usd


def build_budget_fallback_decision(
    ticket: SupportTicket,
    policy_version: str,
    spent_usd: float,
    max_cost_usd: float,
) -> TriageDecision:
    """Construct a safe Tier-2 escalation decision when the cost ceiling triggers."""
    return TriageDecision(
        ticket_id=ticket.ticket_id,
        action=PolicyAction.ESCALATE_TIER2,
        confidence=1.0,
        extracted=ExtractedTicketFields(
            account_tier=ticket.account_tier,
            invoice_id=ticket.invoice_id,
            sla_breach=False,
            requested_refund_usd=round(ticket.requested_refund_usd or 0.0, 2),
            approved_credit_usd=0.0,
            intent_namespace=ticket.intent_namespace,
        ),
        rationale=(
            f"Budget circuit breaker triggered (spent=${spent_usd:.6f}, "
            f"cap=${max_cost_usd:.6f}); halted further model calls and escalated safely."
        ),
        customer_response=(
            "Your request has been escalated to our Tier-2 support team for manual review."
        ),
        policy_version=policy_version,
        security_risk=False,
        budget_exceeded=True,
        guardrail_overrides=["budget_circuit_breaker"],
    )

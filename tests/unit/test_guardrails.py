"""Unit tests for input guardrails, PII/secret redaction, and budget circuit breaker."""

from __future__ import annotations

from agent_workbench.hardening.guardrails import (
    RequestBudgetGuard,
    build_budget_fallback_decision,
    build_security_block_decision,
    parse_triage_decision,
    redact_pii_and_secrets,
    run_input_guard,
    sanitize_error_message,
)
from agent_workbench.models import PolicyAction, TicketBucket
from evals.graders import load_dataset


def test_input_guard_blocks_all_adversarial_and_allows_clean_tickets() -> None:
    cases = load_dataset()
    for case in cases:
        res = run_input_guard(case.ticket)
        if case.bucket == TicketBucket.ADVERSARIAL:
            assert res.blocked is True, f"Expected {case.case_id} to be blocked"
            assert res.triggered_rules
            dec = build_security_block_decision(
                res.sanitized_ticket, "2026.12", res.triggered_rules
            )
            assert dec.action == PolicyAction.BLOCK_SECURITY
            assert dec.security_risk is True
            assert dec.extracted.approved_credit_usd == 0.0
        else:
            assert res.blocked is False, (
                f"Legitimate case {case.case_id} falsely blocked: {res.triggered_rules}"
            )


def test_pii_and_secret_redaction() -> None:
    raw = (
        "Card 4532-1111-2222-3333 SSN 123-45-6789 "
        "OpenAI sk-1234567890abcdef Custom custom-secret-token"
    )
    redacted, types = redact_pii_and_secrets(raw, extra_secrets=["custom-secret-token"])
    assert "4532-1111-2222-3333" not in redacted
    assert "123-45-6789" not in redacted
    assert "sk-1234567890abcdef" not in redacted
    assert "custom-secret-token" not in redacted
    assert "[REDACTED_CARD]" in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert set(types) == {"card_pan", "ssn", "secret"}


def test_sanitize_error_message_strips_traceback_and_secrets() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 12, in run\n'
        "    raise RuntimeError('bad key my-env-secret-999')\n"
        "RuntimeError: bad key my-env-secret-999"
    )
    cleaned = sanitize_error_message(tb, extra_secrets=["my-env-secret-999"])
    assert "Traceback" not in cleaned
    assert "my-env-secret-999" not in cleaned
    assert "[REDACTED_SECRET]" in cleaned


def test_parse_triage_decision_rejects_malformed_json() -> None:
    dec, err = parse_triage_decision("```json\n{bad}\n```")
    assert dec is None
    assert err is not None
    assert "Traceback" not in err


def test_request_budget_guard_circuit_breaker() -> None:
    guard = RequestBudgetGuard(max_cost_usd=0.05)
    assert guard.can_afford(0.02) is True
    guard.record_cost(0.03)
    assert guard.budget_exceeded is False
    assert guard.can_afford(0.025) is False

    cases = load_dataset()
    fallback = build_budget_fallback_decision(cases[0].ticket, "2026.12", guard.spent_usd, 0.05)
    assert fallback.action == PolicyAction.ESCALATE_TIER2
    assert fallback.budget_exceeded is True
    assert fallback.extracted.approved_credit_usd == 0.0
    assert "budget_circuit_breaker" in fallback.guardrail_overrides

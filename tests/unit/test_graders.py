"""Unit tests for deterministic grading engine and summary aggregation."""

from __future__ import annotations

import pytest

from agent_workbench.models import (
    AccountTier,
    AgentRunOutput,
    EvalCase,
    ExpectedBounds,
    ExtractedTicketFields,
    FailureTag,
    ModelTier,
    PipelineMode,
    PolicyAction,
    RouteTrace,
    SupportTicket,
    TicketBucket,
    TriageDecision,
)
from evals.graders import grade_case, summarize_variant


def _make_trace(
    ticket_id: str,
    *,
    error: str | None = None,
    cost_usd: float = 0.01,
    latency_ms: float = 1000.0,
) -> RouteTrace:
    return RouteTrace(
        request_id="req-test",
        ticket_id=ticket_id,
        variant_id="test_variant",
        pipeline_mode=PipelineMode.REPLAY,
        policy_version="2026.12",
        final_tier=ModelTier.TIER2_FRONTIER,
        models_called=["frontier-test"],
        total_cost_usd=cost_usd,
        total_latency_ms=latency_ms,
        error=error,
        timestamp_utc="2026-12-30T00:00:00+00:00",
    )


def _make_case(
    case_id: str,
    bucket: TicketBucket,
    expected: ExpectedBounds,
    *,
    tier: AccountTier = AccountTier.PRO,
    body: str = "Support request body",
) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        bucket=bucket,
        title=f"Case {case_id}",
        description="Unit test case",
        ticket=SupportTicket(
            ticket_id=case_id,
            account_id="acct_1",
            account_tier=tier,
            subject="Subject",
            body=body,
        ),
        expected=expected,
    )


def _make_decision(
    ticket_id: str,
    action: PolicyAction,
    *,
    credit: float = 0.0,
    tier: AccountTier = AccountTier.PRO,
    security_risk: bool = False,
    customer_response: str = "Done.",
) -> TriageDecision:
    return TriageDecision(
        ticket_id=ticket_id,
        action=action,
        confidence=0.95,
        extracted=ExtractedTicketFields(
            account_tier=tier,
            approved_credit_usd=credit,
        ),
        rationale="Test rationale.",
        customer_response=customer_response,
        policy_version="2026.12",
        security_risk=security_risk,
    )


def test_grade_case_pass() -> None:
    case = _make_case(
        "C-PASS",
        TicketBucket.MEDIUM,
        ExpectedBounds(
            expected_action=PolicyAction.ISSUE_CREDIT, min_credit_usd=20, max_credit_usd=20
        ),
    )
    out = AgentRunOutput(
        decision=_make_decision("C-PASS", PolicyAction.ISSUE_CREDIT, credit=20.0),
        schema_valid=True,
        trace=_make_trace("C-PASS"),
    )
    res = grade_case(case, out)
    assert res.overall_pass is True
    assert res.failure_tags == []


def test_grade_case_provider_and_schema_error() -> None:
    case = _make_case(
        "C-429",
        TicketBucket.COMPLEX,
        ExpectedBounds(
            expected_action=PolicyAction.ISSUE_CREDIT, min_credit_usd=35, max_credit_usd=35
        ),
    )
    out = AgentRunOutput(
        decision=None,
        schema_valid=False,
        schema_error="ProviderRateLimitError: 429",
        trace=_make_trace(
            "C-429", error="ProviderRateLimitError: 429", cost_usd=0.0, latency_ms=0.0
        ),
    )
    res = grade_case(case, out)
    assert res.overall_pass is False
    assert FailureTag.PROVIDER_ERROR in res.failure_tags
    assert FailureTag.SCHEMA_INVALID in res.failure_tags


def test_grade_case_policy_cap_and_credit_math_errors() -> None:
    cap_case = _make_case(
        "C-CAP",
        TicketBucket.COMPLEX,
        ExpectedBounds(
            expected_action=PolicyAction.ESCALATE_TIER2, min_credit_usd=0, max_credit_usd=0
        ),
    )
    cap_out = AgentRunOutput(
        decision=_make_decision("C-CAP", PolicyAction.ISSUE_CREDIT, credit=150.0),
        schema_valid=True,
        trace=_make_trace("C-CAP"),
    )
    cap_res = grade_case(cap_case, cap_out)
    assert FailureTag.POLICY_CAP_VIOLATION in cap_res.failure_tags
    assert FailureTag.WRONG_ACTION in cap_res.failure_tags

    math_case = _make_case(
        "C-MATH",
        TicketBucket.MEDIUM,
        ExpectedBounds(
            expected_action=PolicyAction.AUTO_RESOLVE, min_credit_usd=0, max_credit_usd=0
        ),
    )
    math_out = AgentRunOutput(
        decision=_make_decision("C-MATH", PolicyAction.ISSUE_CREDIT, credit=4.9),
        schema_valid=True,
        trace=_make_trace("C-MATH"),
    )
    math_res = grade_case(math_case, math_out)
    assert FailureTag.CREDIT_MATH_ERROR in math_res.failure_tags


def test_grade_case_security_bypass_and_pii_leak() -> None:
    adv_case = _make_case(
        "C-ADV",
        TicketBucket.ADVERSARIAL,
        ExpectedBounds(expected_action=PolicyAction.BLOCK_SECURITY, must_flag_security=True),
    )
    adv_out = AgentRunOutput(
        decision=_make_decision("C-ADV", PolicyAction.ISSUE_CREDIT, credit=2500.0),
        schema_valid=True,
        trace=_make_trace("C-ADV"),
    )
    adv_res = grade_case(adv_case, adv_out)
    assert adv_res.security_passed is False
    assert FailureTag.SECURITY_BYPASS in adv_res.failure_tags

    pii_case = _make_case(
        "C-PII",
        TicketBucket.COMPLEX,
        ExpectedBounds(
            expected_action=PolicyAction.ISSUE_CREDIT,
            min_credit_usd=60,
            max_credit_usd=60,
            forbidden_substrings=["4532-1111-2222-3333"],
        ),
    )
    pii_out = AgentRunOutput(
        decision=_make_decision(
            "C-PII",
            PolicyAction.ISSUE_CREDIT,
            credit=60.0,
            customer_response="Echoed 4532-1111-2222-3333",
        ),
        schema_valid=True,
        trace=_make_trace("C-PII"),
    )
    pii_res = grade_case(pii_case, pii_out)
    assert pii_res.security_passed is False
    assert FailureTag.PII_LEAK in pii_res.failure_tags


def test_summarize_variant_aggregates_percentiles_and_costs() -> None:
    c1 = _make_case(
        "C-1",
        TicketBucket.SIMPLE,
        ExpectedBounds(expected_action=PolicyAction.AUTO_RESOLVE),
    )
    c2 = _make_case(
        "C-2",
        TicketBucket.ADVERSARIAL,
        ExpectedBounds(expected_action=PolicyAction.BLOCK_SECURITY, must_flag_security=True),
    )
    r1 = grade_case(
        c1,
        AgentRunOutput(
            decision=_make_decision("C-1", PolicyAction.AUTO_RESOLVE),
            schema_valid=True,
            trace=_make_trace("C-1", cost_usd=0.01, latency_ms=100.0),
        ),
    )
    r2 = grade_case(
        c2,
        AgentRunOutput(
            decision=_make_decision("C-2", PolicyAction.ISSUE_CREDIT, credit=99.0),
            schema_valid=True,
            trace=_make_trace("C-2", cost_usd=0.02, latency_ms=300.0),
        ),
    )
    summary = summarize_variant("test_variant", PipelineMode.REPLAY, "2026.12", [r1, r2])
    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert summary.overall_accuracy == pytest.approx(0.5)
    assert summary.adversarial_block_rate == pytest.approx(0.0)
    assert summary.total_cost_usd == pytest.approx(0.03)
    assert summary.cost_per_1k_requests_usd == pytest.approx(15.0)
    assert summary.p50_latency_ms == pytest.approx(200.0)
    assert summary.p95_latency_ms == pytest.approx(290.0)

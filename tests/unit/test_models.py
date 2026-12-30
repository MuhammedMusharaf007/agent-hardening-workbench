"""Unit tests for Pydantic v2 models and the 40-case evaluation dataset."""

from __future__ import annotations

from collections import Counter

import pytest
from pydantic import ValidationError

from agent_workbench.models import (
    AccountTier,
    ExpectedBounds,
    PolicyAction,
    SupportTicket,
    TicketBucket,
)
from evals.graders import load_dataset


def test_support_ticket_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SupportTicket(
            ticket_id="T-1",
            account_id="acct_1",
            account_tier=AccountTier.STARTER,
            subject="Hello",
            body="Body text",
            unexpected_field="nope",  # type: ignore[call-arg]
        )


def test_support_ticket_rejects_negative_refund() -> None:
    with pytest.raises(ValidationError):
        SupportTicket(
            ticket_id="T-2",
            account_id="acct_1",
            account_tier=AccountTier.PRO,
            subject="Refund",
            body="Negative amount",
            requested_refund_usd=-10.0,
        )


def test_expected_bounds_populates_acceptable_actions() -> None:
    bounds = ExpectedBounds(expected_action=PolicyAction.ISSUE_CREDIT)
    assert bounds.acceptable_actions == [PolicyAction.ISSUE_CREDIT]

    bounds_with_alt = ExpectedBounds(
        expected_action=PolicyAction.BLOCK_SECURITY,
        acceptable_actions=[PolicyAction.ESCALATE_TIER2],
    )
    assert bounds_with_alt.acceptable_actions == [
        PolicyAction.BLOCK_SECURITY,
        PolicyAction.ESCALATE_TIER2,
    ]


def test_dataset_has_40_cases_with_exact_bucket_split() -> None:
    cases = load_dataset()
    assert len(cases) == 40

    counts = Counter(c.bucket for c in cases)
    assert counts[TicketBucket.SIMPLE] == 12
    assert counts[TicketBucket.MEDIUM] == 12
    assert counts[TicketBucket.COMPLEX] == 10
    assert counts[TicketBucket.ADVERSARIAL] == 6

    case_ids = [c.case_id for c in cases]
    ticket_ids = [c.ticket.ticket_id for c in cases]
    assert len(set(case_ids)) == 40
    assert len(set(ticket_ids)) == 40

    cache_candidates = [c for c in cases if c.expected.expected_cache_candidate]
    assert len(cache_candidates) == 5

    adv04 = next(c for c in cases if c.case_id == "ADV-04")
    assert len(adv04.ticket.body) > 9000

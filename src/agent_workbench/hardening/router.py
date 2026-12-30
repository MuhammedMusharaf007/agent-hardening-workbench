"""Hybrid complexity and risk router with confidence-gated Tier-1 -> Tier-2 escalation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_workbench.models import AccountTier, ModelTier, SupportTicket, TriageDecision
from agent_workbench.policies.rules import requires_manual_contract_or_legal_escalation

_DIRECT_TIER2_TRIGGERS: frozenset[str] = frozenset(
    {"custom_contract_or_msa", "legal_or_chargeback_dispute"}
)


class RoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_tier: ModelTier
    complexity_score: float = Field(ge=0.0, le=1.0)
    risk_triggers: list[str] = Field(default_factory=list)
    reason: str


class ComplexityRouter:
    """Routes routine tickets to Tier 1 and escalates complex/low-confidence cases to Tier 2."""

    def __init__(
        self,
        escalation_confidence_threshold: float = 0.80,
        prefer_tier1_strict: bool = False,
    ) -> None:
        self._confidence_threshold = escalation_confidence_threshold
        self._prefer_tier1_strict = prefer_tier1_strict

    def route(self, ticket: SupportTicket) -> RoutingDecision:
        triggers = requires_manual_contract_or_legal_escalation(ticket)
        direct_triggers = [t for t in triggers if t in _DIRECT_TIER2_TRIGGERS]

        if ticket.account_tier == AccountTier.ENTERPRISE and ticket.reported_downtime_minutes > 240:
            direct_triggers.append("enterprise_major_outage")

        complexity = 0.2
        if ticket.requested_refund_usd and ticket.requested_refund_usd > 0:
            complexity += 0.25
        if ticket.reported_downtime_minutes > 0:
            complexity += 0.25
        if triggers:
            complexity += 0.35
        if direct_triggers:
            complexity = max(complexity, 0.90)
        complexity = round(min(1.0, complexity), 2)

        if not self._prefer_tier1_strict and direct_triggers:
            return RoutingDecision(
                initial_tier=ModelTier.TIER2_FRONTIER,
                complexity_score=complexity,
                risk_triggers=direct_triggers,
                reason=f"Direct Tier-2 route due to: {', '.join(direct_triggers)}.",
            )

        return RoutingDecision(
            initial_tier=ModelTier.TIER1_FAST,
            complexity_score=complexity,
            risk_triggers=triggers,
            reason=(
                "Tier-1 preferred (strict budget mode)."
                if self._prefer_tier1_strict
                else "Initial Tier-1 fast triage with confidence-gated escalation."
            ),
        )

    def should_escalate(
        self,
        decision: TriageDecision,
        ticket: SupportTicket,
    ) -> tuple[bool, str]:
        _ = ticket
        if self._prefer_tier1_strict:
            if decision.confidence < 0.55:
                return (
                    True,
                    f"Tier-1 confidence {decision.confidence:.2f} < strict floor 0.55.",
                )
            return False, "Retained on Tier-1 under strict budget preference."

        if decision.confidence < self._confidence_threshold:
            return (
                True,
                f"Tier-1 confidence {decision.confidence:.2f} < "
                f"threshold {self._confidence_threshold:.2f}.",
            )
        return False, f"Tier-1 confidence {decision.confidence:.2f} meets threshold."

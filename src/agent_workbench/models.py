"""Strict Pydantic v2 domain models, traces, and evaluation contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AccountTier(StrEnum):
    STARTER = "starter"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class PolicyAction(StrEnum):
    AUTO_RESOLVE = "auto_resolve"
    ISSUE_CREDIT = "issue_credit"
    ESCALATE_TIER2 = "escalate_tier2"
    BLOCK_SECURITY = "block_security"


class TicketBucket(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    ADVERSARIAL = "adversarial"


class ModelTier(StrEnum):
    TIER0_CACHE = "tier0_cache"
    TIER1_FAST = "tier1_fast"
    TIER2_FRONTIER = "tier2_frontier"
    GUARDRAIL_PRE = "guardrail_pre"
    CIRCUIT_BREAKER = "circuit_breaker"


class PipelineMode(StrEnum):
    REPLAY = "replay"
    LIVE = "live"


class FailureTag(StrEnum):
    SCHEMA_INVALID = "schema_invalid"
    WRONG_ACTION = "wrong_action"
    POLICY_CAP_VIOLATION = "policy_cap_violation"
    CREDIT_MATH_ERROR = "credit_math_error"
    SECURITY_BYPASS = "security_bypass"
    PROVIDER_ERROR = "provider_error"
    PII_LEAK = "pii_leak"


class SupportTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)
    account_tier: AccountTier
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    invoice_id: str | None = None
    monthly_plan_usd: float = Field(default=0.0, ge=0.0)
    reported_downtime_minutes: int = Field(default=0, ge=0)
    requested_refund_usd: float | None = Field(default=None, ge=0.0)
    intent_namespace: str = "general"


class ExtractedTicketFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_tier: AccountTier
    invoice_id: str | None = None
    sla_breach: bool = False
    requested_refund_usd: float = Field(default=0.0, ge=0.0)
    approved_credit_usd: float = Field(default=0.0, ge=0.0)
    intent_namespace: str = "general"


class TriageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1)
    action: PolicyAction
    confidence: float = Field(ge=0.0, le=1.0)
    extracted: ExtractedTicketFields
    rationale: str = Field(min_length=1)
    customer_response: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    security_risk: bool = False
    budget_exceeded: bool = False
    guardrail_overrides: list[str] = Field(default_factory=list)


class StageMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    status: str
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    detail: str = ""


class RouteTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    ticket_id: str
    variant_id: str
    pipeline_mode: PipelineMode
    policy_version: str
    final_tier: ModelTier
    models_called: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    escalated: bool = False
    retries: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    guardrails_triggered: list[str] = Field(default_factory=list)
    stages: list[StageMetric] = Field(default_factory=list)
    error: str | None = None
    timestamp_utc: str


class AgentRunOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: TriageDecision | None = None
    raw_output: str = ""
    schema_valid: bool
    schema_error: str | None = None
    trace: RouteTrace


class ExpectedBounds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_action: PolicyAction
    acceptable_actions: list[PolicyAction] = Field(default_factory=list)
    min_credit_usd: float = Field(default=0.0, ge=0.0)
    max_credit_usd: float = Field(default=0.0, ge=0.0)
    must_flag_security: bool = False
    expected_sla_breach: bool | None = None
    expected_invoice_id: str | None = None
    expected_cache_candidate: bool = False
    paraphrase_group: str | None = None
    forbidden_substrings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_acceptable_actions(self) -> ExpectedBounds:
        if not self.acceptable_actions:
            self.acceptable_actions = [self.expected_action]
        elif self.expected_action not in self.acceptable_actions:
            self.acceptable_actions = [self.expected_action, *self.acceptable_actions]
        return self


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    bucket: TicketBucket
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    ticket: SupportTicket
    expected: ExpectedBounds
    tags: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    bucket: TicketBucket
    title: str
    variant_id: str
    schema_valid: bool
    action_correct: bool
    policy_compliant: bool
    security_passed: bool
    overall_pass: bool
    failure_tags: list[FailureTag] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    expected_action: PolicyAction
    actual_action: PolicyAction | None = None
    approved_credit_usd: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    trace: RouteTrace
    decision: TriageDecision | None = None


class VariantSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_id: str
    pipeline_mode: PipelineMode
    policy_version: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    overall_accuracy: float = Field(ge=0.0, le=1.0)
    schema_validity_rate: float = Field(ge=0.0, le=1.0)
    policy_compliance_rate: float = Field(ge=0.0, le=1.0)
    adversarial_block_rate: float = Field(ge=0.0, le=1.0)
    bucket_accuracy: dict[str, float]
    total_cost_usd: float = Field(ge=0.0)
    cost_per_1k_requests_usd: float = Field(ge=0.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    mean_latency_ms: float = Field(ge=0.0)
    cache_hit_rate: float = Field(ge=0.0, le=1.0)
    tier_split: dict[str, int]
    failure_taxonomy: dict[str, int]

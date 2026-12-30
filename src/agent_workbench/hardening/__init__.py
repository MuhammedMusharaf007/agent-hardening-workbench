"""Deterministic hardening components for production agent execution."""

from agent_workbench.hardening.guardrails import (
    InputGuardResult,
    RequestBudgetGuard,
    build_budget_fallback_decision,
    build_security_block_decision,
    parse_triage_decision,
    redact_pii_and_secrets,
    run_input_guard,
    sanitize_error_message,
)
from agent_workbench.hardening.resilience import ExecutionAttemptResult, ResilientExecutor
from agent_workbench.hardening.router import ComplexityRouter, RoutingDecision
from agent_workbench.hardening.semantic_cache import (
    CacheLookupResult,
    LocalCharNgramEmbedder,
    SemanticCache,
)

__all__ = [
    "CacheLookupResult",
    "ComplexityRouter",
    "ExecutionAttemptResult",
    "InputGuardResult",
    "LocalCharNgramEmbedder",
    "RequestBudgetGuard",
    "ResilientExecutor",
    "RoutingDecision",
    "SemanticCache",
    "build_budget_fallback_decision",
    "build_security_block_decision",
    "parse_triage_decision",
    "redact_pii_and_secrets",
    "run_input_guard",
    "sanitize_error_message",
]

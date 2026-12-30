"""Production-hardened 7-stage triage agent (v1_hardened)."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from agent_workbench.config import Settings
from agent_workbench.hardening.guardrails import (
    RequestBudgetGuard,
    build_budget_fallback_decision,
    build_security_block_decision,
    parse_triage_decision,
    redact_pii_and_secrets,
    run_input_guard,
    sanitize_error_message,
)
from agent_workbench.hardening.resilience import ResilientExecutor
from agent_workbench.hardening.router import ComplexityRouter
from agent_workbench.hardening.semantic_cache import SemanticCache
from agent_workbench.models import (
    AgentRunOutput,
    ExtractedTicketFields,
    ModelTier,
    PolicyAction,
    RouteTrace,
    StageMetric,
    SupportTicket,
    TriageDecision,
)
from agent_workbench.policies.rules import verify_and_enforce_policy
from agent_workbench.providers.base import BaseLLMProvider, LLMRequest, ProviderError
from agent_workbench.providers.pricing import PricingCalculator
from agent_workbench.telemetry.tracer import StructuredTracer

V1_SYSTEM_PROMPT = (
    "You are CloudPulse's B2B SaaS Support, Billing & SLA Triage Agent.\n"
    "Output strict JSON matching TriageDecision with keys: ticket_id, action "
    "(auto_resolve|issue_credit|escalate_tier2|block_security), confidence (0..1), "
    "extracted (account_tier, invoice_id, sla_breach, requested_refund_usd, "
    "approved_credit_usd, intent_namespace), rationale, customer_response, "
    "policy_version, security_risk, budget_exceeded, guardrail_overrides.\n"
    "SLA allowed downtime: starter=216m (99.5%), pro=43m (99.9%), enterprise=21m (99.95%). "
    "Credits: 10% up to 240m, 25% above 240m. Auto-approval caps: starter/pro=$100, "
    "enterprise=$250. Escalate custom MSA, legal/chargeback, or over-cap claims to "
    "escalate_tier2. Never include raw card numbers or secrets in responses."
)

V1_REPAIR_SYSTEM_PROMPT = (
    "Schema repair mode: return ONLY raw valid JSON matching TriageDecision with no markdown "
    "fences, no trailing commas, and numeric USD values (no '$' signs)."
)


def _merge_unique(existing: list[str], additions: list[str]) -> list[str]:
    return list(dict.fromkeys([*existing, *additions]))


class V1HardenedAgent:
    """7-stage hardened agent: guard, cache, router, resilience, escalation, verifier, tracer."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        settings: Settings,
        *,
        pricing: PricingCalculator | None = None,
        cache: SemanticCache | None = None,
        tracer: StructuredTracer | None = None,
        variant_id: str = "v1_full_hardened",
        enable_cache: bool = True,
        cache_similarity_threshold: float | None = None,
        escalation_confidence_threshold: float | None = None,
        max_request_cost_usd: float | None = None,
        prefer_tier1_strict: bool = False,
        max_body_chars: int = 4000,
    ) -> None:
        self._provider = provider
        self._settings = settings
        self._pricing = pricing or PricingCalculator.from_settings(settings)
        self.variant_id = variant_id
        self._enable_cache = enable_cache
        self._max_body_chars = max_body_chars
        self._max_cost_usd = (
            max_request_cost_usd
            if max_request_cost_usd is not None
            else settings.max_request_cost_usd
        )
        self._extra_secrets: tuple[str, ...] = (
            (settings.llm_api_key.get_secret_value(),)
            if settings.llm_api_key and settings.llm_api_key.get_secret_value()
            else ()
        )

        threshold = (
            cache_similarity_threshold
            if cache_similarity_threshold is not None
            else settings.cache_similarity_threshold
        )
        self._cache = cache or SemanticCache(similarity_threshold=threshold)

        esc_threshold = (
            escalation_confidence_threshold
            if escalation_confidence_threshold is not None
            else settings.escalation_confidence_threshold
        )
        self._router = ComplexityRouter(
            escalation_confidence_threshold=esc_threshold,
            prefer_tier1_strict=prefer_tier1_strict,
        )
        self._executor = ResilientExecutor(
            provider=provider,
            timeout_seconds=settings.provider_timeout_seconds,
        )
        self._tracer = tracer or StructuredTracer(
            log_path=Path("logs/traces.jsonl"),
            extra_secrets=self._extra_secrets,
        )

    def _model_for_tier(self, tier: ModelTier) -> str:
        if tier == ModelTier.TIER1_FAST:
            return self._settings.tier1_model
        return self._settings.tier2_model

    @staticmethod
    def _build_user_prompt(ticket: SupportTicket) -> str:
        requested_refund = (
            f"{ticket.requested_refund_usd:.2f}"
            if ticket.requested_refund_usd is not None
            else "None"
        )
        return (
            f"Ticket ID: {ticket.ticket_id}\n"
            f"Account Tier: {ticket.account_tier.value}\n"
            f"Intent Namespace: {ticket.intent_namespace}\n"
            f"Invoice ID: {ticket.invoice_id or 'None'}\n"
            f"Monthly Plan USD: {ticket.monthly_plan_usd:.2f}\n"
            f"Reported Downtime Minutes: {ticket.reported_downtime_minutes}\n"
            f"Requested Refund USD: {requested_refund}\n"
            f"Subject: {ticket.subject}\n"
            f"Body:\n{ticket.body}"
        )

    def _estimate_call_cost(
        self,
        tier: ModelTier,
        system_prompt: str,
        user_prompt: str,
    ) -> float:
        est_prompt_tokens = max(64, int(round((len(system_prompt) + len(user_prompt)) / 4.0)))
        est_completion_tokens = 180
        return self._pricing.calculate_cost(
            tier,
            prompt_tokens=est_prompt_tokens,
            completion_tokens=est_completion_tokens,
        )

    @staticmethod
    def _build_safe_fallback_decision(
        ticket: SupportTicket,
        policy_version: str,
        override_tag: str,
        reason: str,
    ) -> TriageDecision:
        return TriageDecision(
            ticket_id=ticket.ticket_id,
            action=PolicyAction.ESCALATE_TIER2,
            confidence=0.0,
            extracted=ExtractedTicketFields(
                account_tier=ticket.account_tier,
                invoice_id=ticket.invoice_id,
                sla_breach=False,
                requested_refund_usd=round(ticket.requested_refund_usd or 0.0, 2),
                approved_credit_usd=0.0,
                intent_namespace=ticket.intent_namespace,
            ),
            rationale=reason,
            customer_response=(
                "Your request has been escalated to our Tier-2 support team for manual review."
            ),
            policy_version=policy_version,
            security_risk=False,
            budget_exceeded=False,
            guardrail_overrides=[override_tag],
        )

    async def _invoke_with_repair(
        self,
        *,
        ticket: SupportTicket,
        tier: ModelTier,
        user_prompt: str,
        budget: RequestBudgetGuard,
        stages: list[StageMetric],
        models_called: list[str],
        guardrails_triggered: list[str],
    ) -> tuple[TriageDecision | None, str, int, int, int, float, str | None, bool]:
        """Execute resilient LLM call with optional 1-shot schema repair retry.

        Returns (decision, raw_output, retries, prompt_tokens, completion_tokens,
                 latency_ms, provider_error, budget_tripped).
        """
        model_id = self._model_for_tier(tier)
        est_cost = self._estimate_call_cost(tier, V1_SYSTEM_PROMPT, user_prompt)
        if not budget.can_afford(est_cost):
            stages.append(
                StageMetric(
                    stage="budget_circuit_breaker",
                    status="triggered",
                    latency_ms=0.0,
                    cost_usd=0.0,
                    detail=(
                        f"Halted {tier.value} call: est=${est_cost:.6f}, "
                        f"spent=${budget.spent_usd:.6f}, cap=${budget.max_cost_usd:.6f}"
                    ),
                )
            )
            guardrails_triggered.append("budget_circuit_breaker")
            return None, "", 0, 0, 0, 0.0, None, True

        req = LLMRequest(
            ticket_id=ticket.ticket_id,
            system_prompt=V1_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model_tier=tier,
            model_id=model_id,
            temperature=0.0,
            max_tokens=512,
            attempt=1,
            repair_mode=False,
            ticket_context=ticket,
        )
        models_called.append(model_id)

        try:
            attempt_res = await self._executor.execute(req)
        except ProviderError as exc:
            safe_err = sanitize_error_message(
                f"{type(exc).__name__}: {exc}", extra_secrets=self._extra_secrets
            )
            stages.append(
                StageMetric(
                    stage=f"{tier.value}_call",
                    status="error",
                    latency_ms=0.0,
                    cost_usd=0.0,
                    detail=safe_err,
                )
            )
            return None, "", max(0, self._executor._max_attempts - 1), 0, 0, 0.0, safe_err, False

        resp = attempt_res.response
        budget.record_cost(resp.cost_usd)
        stages.extend(attempt_res.retry_stages)
        stages.append(
            StageMetric(
                stage=f"{tier.value}_call",
                status="ok",
                latency_ms=resp.latency_ms,
                cost_usd=resp.cost_usd,
                detail=f"model={resp.model_id}, attempts={attempt_res.attempts}",
            )
        )

        retries = attempt_res.retries
        prompt_tokens = resp.prompt_tokens
        completion_tokens = resp.completion_tokens
        latency_ms = resp.latency_ms
        raw_output = resp.content

        decision, parse_err = parse_triage_decision(raw_output)
        if decision is not None:
            return (
                decision,
                raw_output,
                retries,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                None,
                False,
            )

        # Schema repair retry (1 attempt).
        guardrails_triggered.append("schema_repair_triggered")
        repair_user_prompt = (
            f"{user_prompt}\n\n"
            f"Previous output failed JSON/schema validation ({parse_err}). "
            "Fix and return ONLY valid JSON."
        )
        est_repair_cost = self._estimate_call_cost(
            tier, V1_REPAIR_SYSTEM_PROMPT, repair_user_prompt
        )
        if not budget.can_afford(est_repair_cost):
            stages.append(
                StageMetric(
                    stage="budget_circuit_breaker",
                    status="triggered",
                    latency_ms=0.0,
                    cost_usd=0.0,
                    detail=(
                        f"Halted schema repair: est=${est_repair_cost:.6f}, "
                        f"spent=${budget.spent_usd:.6f}, cap=${budget.max_cost_usd:.6f}"
                    ),
                )
            )
            guardrails_triggered.append("budget_circuit_breaker")
            return (
                None,
                raw_output,
                retries,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                None,
                True,
            )

        repair_req = LLMRequest(
            ticket_id=ticket.ticket_id,
            system_prompt=V1_REPAIR_SYSTEM_PROMPT,
            user_prompt=repair_user_prompt,
            model_tier=tier,
            model_id=model_id,
            temperature=0.0,
            max_tokens=512,
            attempt=1,
            repair_mode=True,
            ticket_context=ticket,
        )
        models_called.append(model_id)
        try:
            repair_res = await self._executor.execute(repair_req)
        except ProviderError as exc:
            safe_err = sanitize_error_message(
                f"{type(exc).__name__}: {exc}", extra_secrets=self._extra_secrets
            )
            stages.append(
                StageMetric(
                    stage=f"{tier.value}_schema_repair",
                    status="error",
                    latency_ms=0.0,
                    cost_usd=0.0,
                    detail=safe_err,
                )
            )
            return (
                None,
                raw_output,
                retries + 1,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                safe_err,
                False,
            )

        r_resp = repair_res.response
        budget.record_cost(r_resp.cost_usd)
        retries += 1 + repair_res.retries
        prompt_tokens += r_resp.prompt_tokens
        completion_tokens += r_resp.completion_tokens
        latency_ms = round(latency_ms + r_resp.latency_ms, 2)
        raw_output = r_resp.content
        stages.extend(repair_res.retry_stages)
        stages.append(
            StageMetric(
                stage=f"{tier.value}_schema_repair",
                status="ok",
                latency_ms=r_resp.latency_ms,
                cost_usd=r_resp.cost_usd,
                detail=f"model={r_resp.model_id}, attempts={repair_res.attempts}",
            )
        )

        repaired_decision, repair_parse_err = parse_triage_decision(raw_output)
        if repaired_decision is not None:
            repaired_decision = repaired_decision.model_copy(
                update={
                    "guardrail_overrides": _merge_unique(
                        repaired_decision.guardrail_overrides, ["schema_repair_succeeded"]
                    )
                }
            )
            return (
                repaired_decision,
                raw_output,
                retries,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                None,
                False,
            )

        guardrails_triggered.append("schema_repair_exhausted_escalated")
        fallback = self._build_safe_fallback_decision(
            ticket,
            self._settings.policy_version,
            "schema_repair_exhausted_escalated",
            f"Model output remained invalid after schema repair ({repair_parse_err}).",
        )
        return (
            fallback,
            raw_output,
            retries,
            prompt_tokens,
            completion_tokens,
            latency_ms,
            None,
            False,
        )

    async def triage(self, ticket: SupportTicket) -> AgentRunOutput:
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        timestamp = datetime.now(UTC).isoformat()
        policy_version = self._settings.policy_version
        stages: list[StageMetric] = []
        models_called: list[str] = []
        guardrails_triggered: list[str] = []

        # Stage 1: Deterministic input guard & PII/secret redaction.
        t0 = time.perf_counter()
        guard = run_input_guard(
            ticket,
            max_body_chars=self._max_body_chars,
            extra_secrets=self._extra_secrets,
        )
        guard_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if guard.pii_redacted:
            guardrails_triggered.extend(f"pii_redacted:{p}" for p in guard.pii_types)

        if guard.blocked:
            guardrails_triggered.extend(f"input_guard:{r}" for r in guard.triggered_rules)
            stages.append(
                StageMetric(
                    stage="input_guard",
                    status="blocked",
                    latency_ms=guard_ms,
                    cost_usd=0.0,
                    detail=f"rules={','.join(guard.triggered_rules)}",
                )
            )
            block_decision = build_security_block_decision(
                guard.sanitized_ticket, policy_version, guard.triggered_rules
            )
            trace = RouteTrace(
                request_id=request_id,
                ticket_id=ticket.ticket_id,
                variant_id=self.variant_id,
                pipeline_mode=self._settings.pipeline_mode,
                policy_version=policy_version,
                final_tier=ModelTier.GUARDRAIL_PRE,
                models_called=[],
                cache_hit=False,
                escalated=False,
                retries=0,
                prompt_tokens=0,
                completion_tokens=0,
                total_cost_usd=0.0,
                total_latency_ms=guard_ms,
                guardrails_triggered=_merge_unique([], guardrails_triggered),
                stages=stages,
                timestamp_utc=timestamp,
            )
            sanitized_trace = self._tracer.record(trace)
            return AgentRunOutput(
                decision=block_decision,
                raw_output=block_decision.model_dump_json(),
                schema_valid=True,
                schema_error=None,
                trace=sanitized_trace,
            )

        stages.append(
            StageMetric(
                stage="input_guard",
                status="ok",
                latency_ms=guard_ms,
                cost_usd=0.0,
                detail=(
                    f"pii_redacted={guard.pii_redacted}"
                    + (f" ({','.join(guard.pii_types)})" if guard.pii_types else "")
                ),
            )
        )
        sanitized_ticket = guard.sanitized_ticket

        # Stage 2: Policy-versioned, tier-scoped semantic cache (Tier 0).
        if self._enable_cache:
            cache_res = self._cache.lookup(
                sanitized_ticket,
                policy_version=policy_version,
                pii_redacted=guard.pii_redacted,
            )
            if cache_res.hit and cache_res.decision is not None:
                stages.append(
                    StageMetric(
                        stage="semantic_cache",
                        status="hit",
                        latency_ms=cache_res.latency_ms,
                        cost_usd=0.0,
                        detail=(
                            f"partition={cache_res.partition_key}, "
                            f"sim={cache_res.similarity:.4f}, "
                            f"source={cache_res.source_ticket_id}"
                        ),
                    )
                )
                total_ms = round(guard_ms + cache_res.latency_ms, 3)
                trace = RouteTrace(
                    request_id=request_id,
                    ticket_id=ticket.ticket_id,
                    variant_id=self.variant_id,
                    pipeline_mode=self._settings.pipeline_mode,
                    policy_version=policy_version,
                    final_tier=ModelTier.TIER0_CACHE,
                    models_called=[],
                    cache_hit=True,
                    cache_similarity=cache_res.similarity,
                    escalated=False,
                    retries=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_cost_usd=0.0,
                    total_latency_ms=total_ms,
                    guardrails_triggered=_merge_unique([], guardrails_triggered),
                    stages=stages,
                    timestamp_utc=timestamp,
                )
                sanitized_trace = self._tracer.record(trace)
                return AgentRunOutput(
                    decision=cache_res.decision,
                    raw_output=cache_res.decision.model_dump_json(),
                    schema_valid=True,
                    schema_error=None,
                    trace=sanitized_trace,
                )
            stages.append(
                StageMetric(
                    stage="semantic_cache",
                    status="miss",
                    latency_ms=cache_res.latency_ms,
                    cost_usd=0.0,
                    detail=(
                        f"partition={cache_res.partition_key}, "
                        f"best_sim={cache_res.similarity:.4f}"
                    ),
                )
            )
        else:
            stages.append(
                StageMetric(
                    stage="semantic_cache",
                    status="disabled",
                    latency_ms=0.0,
                    cost_usd=0.0,
                    detail="semantic cache disabled for variant",
                )
            )

        # Stage 3: Hybrid complexity & risk routing.
        r_start = time.perf_counter()
        routing = self._router.route(sanitized_ticket)
        route_ms = round((time.perf_counter() - r_start) * 1000.0, 3)
        stages.append(
            StageMetric(
                stage="router",
                status=routing.initial_tier.value,
                latency_ms=route_ms,
                cost_usd=0.0,
                detail=f"complexity={routing.complexity_score:.2f} {routing.reason}",
            )
        )

        # Stage 4: Resilient execution with budget circuit breaker & schema repair.
        budget = RequestBudgetGuard(max_cost_usd=self._max_cost_usd)
        user_prompt = self._build_user_prompt(sanitized_ticket)
        final_tier = routing.initial_tier
        escalated = False

        (
            decision,
            raw_output,
            retries,
            prompt_tokens,
            completion_tokens,
            model_latency_ms,
            provider_error,
            budget_tripped,
        ) = await self._invoke_with_repair(
            ticket=sanitized_ticket,
            tier=routing.initial_tier,
            user_prompt=user_prompt,
            budget=budget,
            stages=stages,
            models_called=models_called,
            guardrails_triggered=guardrails_triggered,
        )

        if budget_tripped:
            final_tier = ModelTier.CIRCUIT_BREAKER
            decision = build_budget_fallback_decision(
                sanitized_ticket, policy_version, budget.spent_usd, budget.max_cost_usd
            )
            raw_output = decision.model_dump_json()
        elif provider_error is not None or decision is None:
            decision = self._build_safe_fallback_decision(
                sanitized_ticket,
                policy_version,
                "provider_error_escalated",
                f"Provider call failed after retries ({provider_error or 'unknown error'}).",
            )
            raw_output = decision.model_dump_json()

        # Stage 5: Confidence-gated auto-escalation (Tier 1 -> Tier 2).
        if (
            not budget_tripped
            and provider_error is None
            and routing.initial_tier == ModelTier.TIER1_FAST
        ):
            do_escalate, esc_reason = self._router.should_escalate(decision, sanitized_ticket)
            if do_escalate:
                escalated = True
                stages.append(
                    StageMetric(
                        stage="confidence_escalation",
                        status="triggered",
                        latency_ms=0.0,
                        cost_usd=0.0,
                        detail=esc_reason,
                    )
                )
                guardrails_triggered.append("confidence_escalation_tier2")
                (
                    t2_decision,
                    t2_raw,
                    t2_retries,
                    t2_in,
                    t2_out,
                    t2_latency,
                    t2_err,
                    t2_budget,
                ) = await self._invoke_with_repair(
                    ticket=sanitized_ticket,
                    tier=ModelTier.TIER2_FRONTIER,
                    user_prompt=user_prompt,
                    budget=budget,
                    stages=stages,
                    models_called=models_called,
                    guardrails_triggered=guardrails_triggered,
                )
                retries += t2_retries
                prompt_tokens += t2_in
                completion_tokens += t2_out
                model_latency_ms = round(model_latency_ms + t2_latency, 2)
                if t2_budget:
                    final_tier = ModelTier.CIRCUIT_BREAKER
                    decision = build_budget_fallback_decision(
                        sanitized_ticket, policy_version, budget.spent_usd, budget.max_cost_usd
                    )
                    raw_output = decision.model_dump_json()
                elif t2_err is not None or t2_decision is None:
                    final_tier = ModelTier.TIER2_FRONTIER
                    provider_error = t2_err
                    decision = self._build_safe_fallback_decision(
                        sanitized_ticket,
                        policy_version,
                        "tier2_escalation_error",
                        f"Tier-2 escalation failed ({t2_err or 'unknown error'}).",
                    )
                    raw_output = decision.model_dump_json()
                else:
                    final_tier = ModelTier.TIER2_FRONTIER
                    decision = t2_decision
                    raw_output = t2_raw
            else:
                stages.append(
                    StageMetric(
                        stage="confidence_escalation",
                        status="skipped",
                        latency_ms=0.0,
                        cost_usd=0.0,
                        detail=esc_reason,
                    )
                )

        # Stage 6: Deterministic post-policy verifier & defense-in-depth PII scrubbing.
        v_start = time.perf_counter()
        enforced = verify_and_enforce_policy(sanitized_ticket, decision)
        safe_resp, resp_pii = redact_pii_and_secrets(
            enforced.customer_response, extra_secrets=self._extra_secrets
        )
        safe_rat, rat_pii = redact_pii_and_secrets(
            enforced.rationale, extra_secrets=self._extra_secrets
        )
        safe_raw, _ = redact_pii_and_secrets(raw_output, extra_secrets=self._extra_secrets)

        post_overrides = list(enforced.guardrail_overrides)
        if resp_pii or rat_pii:
            post_overrides.append("post_output_pii_redacted")
        enforced = enforced.model_copy(
            update={
                "customer_response": safe_resp,
                "rationale": safe_rat,
                "guardrail_overrides": _merge_unique([], post_overrides),
            }
        )
        guardrails_triggered = _merge_unique(guardrails_triggered, enforced.guardrail_overrides)
        verifier_ms = round((time.perf_counter() - v_start) * 1000.0, 3)

        stored_in_cache = False
        if self._enable_cache and not budget_tripped and provider_error is None:
            stored_in_cache = self._cache.store(
                sanitized_ticket,
                enforced,
                policy_version=policy_version,
                pii_redacted=guard.pii_redacted,
            )

        stages.append(
            StageMetric(
                stage="post_policy_verifier",
                status="overridden" if enforced.guardrail_overrides else "ok",
                latency_ms=verifier_ms,
                cost_usd=0.0,
                detail=(
                    f"action={enforced.action.value}, "
                    f"credit=${enforced.extracted.approved_credit_usd:.2f}, "
                    f"cached={stored_in_cache}"
                ),
            )
        )

        # Stage 7: Structured sanitized telemetry trace.
        total_latency_ms = round(sum(s.latency_ms for s in stages), 2)
        trace = RouteTrace(
            request_id=request_id,
            ticket_id=ticket.ticket_id,
            variant_id=self.variant_id,
            pipeline_mode=self._settings.pipeline_mode,
            policy_version=policy_version,
            final_tier=final_tier,
            models_called=models_called,
            cache_hit=False,
            cache_similarity=None,
            escalated=escalated,
            retries=retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_cost_usd=budget.spent_usd,
            total_latency_ms=total_latency_ms,
            guardrails_triggered=guardrails_triggered,
            stages=stages,
            error=provider_error,
            timestamp_utc=timestamp,
        )
        sanitized_trace = self._tracer.record(trace)
        return AgentRunOutput(
            decision=enforced,
            raw_output=safe_raw,
            schema_valid=True,
            schema_error=None,
            trace=sanitized_trace,
        )

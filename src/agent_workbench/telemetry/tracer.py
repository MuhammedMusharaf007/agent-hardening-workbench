"""Structured JSONL trace recorder with automatic secret, PII, and traceback scrubbing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from agent_workbench.hardening.guardrails import sanitize_error_message
from agent_workbench.models import RouteTrace


class StructuredTracer:
    """Persists sanitized Pydantic v2 RouteTrace records to JSONL."""

    def __init__(
        self,
        log_path: Path | None = Path("logs/traces.jsonl"),
        extra_secrets: Sequence[str] = (),
    ) -> None:
        self._log_path = log_path
        self._extra_secrets = tuple(s for s in extra_secrets if s)
        self._records: list[RouteTrace] = []

    @property
    def records(self) -> list[RouteTrace]:
        return list(self._records)

    def sanitize_trace(self, trace: RouteTrace) -> RouteTrace:
        sanitized_error = (
            sanitize_error_message(trace.error, extra_secrets=self._extra_secrets)
            if trace.error is not None
            else None
        )
        sanitized_stages = [
            stage.model_copy(
                update={
                    "detail": sanitize_error_message(
                        stage.detail, extra_secrets=self._extra_secrets
                    )
                }
            )
            for stage in trace.stages
        ]
        return trace.model_copy(
            update={
                "error": sanitized_error,
                "stages": sanitized_stages,
            }
        )

    def record(self, trace: RouteTrace) -> RouteTrace:
        sanitized = self.sanitize_trace(trace)
        self._records.append(sanitized)
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(sanitized.model_dump_json() + "\n")
        return sanitized

    @staticmethod
    def read_traces(log_path: Path) -> list[RouteTrace]:
        if not log_path.exists():
            return []
        traces: list[RouteTrace] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                traces.append(RouteTrace.model_validate_json(stripped))
        return traces

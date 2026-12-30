"""Unit tests for StructuredTracer JSONL persistence and secret/traceback scrubbing."""

from __future__ import annotations

from pathlib import Path

from agent_workbench.models import ModelTier, PipelineMode, RouteTrace, StageMetric
from agent_workbench.telemetry.tracer import StructuredTracer


def test_tracer_round_trips_jsonl_and_scrubs_secrets(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "traces.jsonl"
    secret = "sentinel-live-key-98765"
    tracer = StructuredTracer(log_path=log_path, extra_secrets=[secret])

    trace = RouteTrace(
        request_id="req-123",
        ticket_id="COMP-10",
        variant_id="v1_full_hardened",
        pipeline_mode=PipelineMode.REPLAY,
        policy_version="2026.12",
        final_tier=ModelTier.TIER1_FAST,
        error=(
            "Traceback (most recent call last):\n"
            '  File "x.py", line 1\n'
            f"RuntimeError: leaked {secret}"
        ),
        stages=[
            StageMetric(
                stage="input_guard",
                status="ok",
                latency_ms=0.2,
                detail=f"card=4532-1111-2222-3333 key={secret}",
            )
        ],
        timestamp_utc="2026-12-30T00:00:00+00:00",
    )

    sanitized = tracer.record(trace)
    assert sanitized.error is not None
    assert "Traceback" not in sanitized.error
    assert secret not in sanitized.error

    raw_text = log_path.read_text(encoding="utf-8")
    assert "Traceback" not in raw_text
    assert secret not in raw_text
    assert "4532-1111-2222-3333" not in raw_text
    assert "[REDACTED_CARD]" in raw_text
    assert "[REDACTED_SECRET]" in raw_text

    loaded = StructuredTracer.read_traces(log_path)
    assert len(loaded) == 1
    assert loaded[0].request_id == "req-123"

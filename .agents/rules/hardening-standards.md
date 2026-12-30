# Hardening Workbench Engineering Standards

These project rules apply to every milestone and change in `agent-hardening-workbench`.

1. **Strict Pydantic v2 Contracts**
   - All domain models, provider requests/responses, triage decisions, telemetry traces, and evaluation datasets/results must be validated with Pydantic v2 (`extra="forbid"` on domain models).
   - Store API secrets in `SecretStr` and never serialize or log raw keys.

2. **Never Fabricate Metrics**
   - Every number in `README.md`, `docs/FAILURE-MODES.md`, and `docs/data/benchmark_snapshot.json` must come directly from executing the evaluation harness (`evals/run_baseline.py` or `evals/run_matrix.py`).

3. **Honest Mode Labeling**
   - Always label outputs, tables, and visualizers with the exact execution mode (`replay` calibrated simulation vs. `live` LLM API calls) and `POLICY_VERSION`.

4. **Deterministic Guardrails Outside the LLM**
   - Never rely solely on system prompt instructions for financial caps, SLA credit math, prompt-injection blocking, PII redaction, cache scoping, or per-request cost ceilings. Enforce them deterministically in Python.

5. **Zero Secrets, PII, or Raw Stack Traces**
   - Customer responses and `logs/traces.jsonl` must never expose raw stack traces, secret env values, or unredacted sensitive identifiers (such as card PANs).

6. **Verify Before Every Checkpoint**
   - Run `uv run ruff check .` and `uv run pytest -v` before concluding every milestone and report exact output.

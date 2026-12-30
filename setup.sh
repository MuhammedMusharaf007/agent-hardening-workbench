#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but not installed or not on PATH." >&2
  exit 1
fi

echo "==> Syncing dependencies with uv..."
uv sync

echo "==> Running ruff linter..."
uv run ruff check .

echo "==> Running unit and integration tests..."
uv run pytest -v

echo "==> Running concurrent 4-variant benchmark matrix..."
uv run python evals/run_matrix.py

echo "==> Running CI regression gate on v1_full_hardened..."
uv run python evals/regression_gate.py

echo "==> Setup and Milestone 3 verification complete."

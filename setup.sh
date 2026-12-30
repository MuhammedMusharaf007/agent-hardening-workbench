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

echo "==> Running Before/After smoke evaluation (v0_baseline vs v1_full_hardened)..."
uv run python evals/run_hardened.py

echo "==> Setup and Milestone 2 smoke checks complete."

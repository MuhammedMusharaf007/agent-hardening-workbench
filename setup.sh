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

echo "==> Running unit test suite..."
uv run pytest -v

echo "==> Running v0_demo baseline smoke evaluation..."
uv run python evals/run_baseline.py

echo "==> Setup and Milestone 1 smoke checks complete."

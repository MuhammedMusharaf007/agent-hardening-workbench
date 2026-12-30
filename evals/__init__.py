"""Evaluation dataset loaders, deterministic graders, matrix runner, and regression gate."""

from evals.graders import DEFAULT_DATASET_PATH, grade_case, load_dataset, summarize_variant
from evals.run_matrix import BenchmarkSnapshot, render_markdown_summary, run_matrix

__all__ = [
    "BenchmarkSnapshot",
    "DEFAULT_DATASET_PATH",
    "grade_case",
    "load_dataset",
    "render_markdown_summary",
    "run_matrix",
    "summarize_variant",
]

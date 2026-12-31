"""Unit tests validating the static GitHub Pages benchmark visualizer in docs/."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"Traceback \(most recent call last\):"),
)


def test_docs_showcase_files_exist() -> None:
    for rel in (
        ".nojekyll",
        "index.html",
        "styles.css",
        "app.js",
        "data/benchmark_snapshot.json",
    ):
        assert (DOCS / rel).exists(), f"Missing docs/{rel}"


def test_index_html_structure_and_links() -> None:
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert "./styles.css" in html
    assert "./app.js" in html
    assert len(re.findall(r"<h1\b", html, flags=re.IGNORECASE)) == 1
    assert 'role="alert"' in html


def test_app_js_syntax_and_safety_guards() -> None:
    js = (DOCS / "app.js").read_text(encoding="utf-8")
    assert "./data/benchmark_snapshot.json" in js
    assert "function escapeHtml(" in js

    proc = subprocess.run(
        ["node", "--check", str(DOCS / "app.js")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_docs_web_assets_contain_no_secrets_or_tracebacks() -> None:
    for name in ("index.html", "styles.css", "app.js", "data/benchmark_snapshot.json"):
        text = (DOCS / name).read_text(encoding="utf-8")
        assert "LLM_API_KEY" not in text
        for pattern in _SECRET_PATTERNS:
            assert pattern.search(text) is None, f"Pattern {pattern.pattern} leaked in docs/{name}"

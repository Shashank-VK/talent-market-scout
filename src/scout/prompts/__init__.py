"""Prompt files (*.md) loaded by name."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """load_prompt("screen") -> contents of prompts/screen.md"""
    return (_DIR / f"{name}.md").read_text(encoding="utf-8")

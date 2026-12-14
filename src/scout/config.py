"""Loaders for config/*.toml (cached). A missing file returns {} so imports never fail.

Files (owners in the build plan): skill_aliases.toml (C), known_agencies.toml, countries.toml,
salary_rules.toml (B).
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@lru_cache(maxsize=None)
def load_toml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def skill_aliases() -> dict[str, Any]:
    return load_toml("skill_aliases.toml")


def known_agencies() -> dict[str, Any]:
    return load_toml("known_agencies.toml")


def countries() -> dict[str, Any]:
    return load_toml("countries.toml")


def salary_rules() -> dict[str, Any]:
    return load_toml("salary_rules.toml")


def clear_cache() -> None:
    load_toml.cache_clear()

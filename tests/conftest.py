"""Shared fixtures. Every test runs offline: fake LLMs, mocked HTTP, frozen run_timestamp."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `fakes` importable

from fakes import FROZEN_NOW, FakeLLM, make_factory  # noqa: E402

from scout import llm  # noqa: E402
from scout.tools import sources  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """No real keys or network in unit/integration tests; cache in a temp dir."""
    for k in ("MODEL_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY",
              "OPENROUTER_API_KEY", "RAPIDAPI_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.setenv(k, "test-key")
    monkeypatch.setenv("SCOUT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SCOUT_OUTPUT_DIR", str(tmp_path / "out"))
    from scout.settings import get_settings

    get_settings.cache_clear()
    yield
    llm.set_model_factory(None)
    sources.set_job_source(None)
    get_settings.cache_clear()


@pytest.fixture
def frozen_now():
    return FROZEN_NOW


@pytest.fixture
def fake_llm():
    """Install one FakeLLM for every role/node; returns it so tests can script responses."""
    model = FakeLLM()
    llm.set_model_factory(make_factory({}, default=model))
    return model


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SCOUT_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test; set SCOUT_LIVE=1")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)

"""The committed .env.example must load as-is: README setup is `cp .env.example .env`."""

from __future__ import annotations

from scout.settings import REPO_ROOT, Settings


def test_env_example_loads_with_blank_values():
    s = Settings(_env_file=str(REPO_ROOT / ".env.example"))
    assert s.scout_fallback_provider is None          # blank `SCOUT_FALLBACK_PROVIDER=` means "none"
    assert s.scout_public is False and s.scout_access_code is None
    assert s.scout_llm_provider == "meta" and s.scout_job_source == "jsearch"

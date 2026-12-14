"""Typed configuration from `.env` / environment (pydantic-settings). Never logs secrets."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

Provider = Literal["meta", "anthropic", "openai", "gemini", "openrouter"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8-sig",   # tolerate a BOM
        extra="ignore",
        env_ignore_empty=True,           # a blank `KEY=` in .env means "use the default"
    )

    # LLM
    scout_llm_provider: Provider = "meta"
    scout_model_reasoning: str = "muse-spark-1.3"
    scout_model_fast: str = "muse-ember-1.1"
    scout_fallback_provider: Provider | None = None
    scout_model_fallback: str | None = None   # same-provider fallback for both roles (e.g. muse-ember-1.1)
    scout_meta_base_url: str = "https://api.meta.ai/v1"
    model_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    # Job source
    scout_job_source: Literal["jsearch", "adzuna"] = "jsearch"
    rapidapi_key: SecretStr | None = None
    jsearch_host: str = "jsearch.p.rapidapi.com"
    adzuna_app_id: SecretStr | None = None
    adzuna_app_key: SecretStr | None = None

    # Runtime
    scout_cache_dir: Path = Field(default=REPO_ROOT / ".cache")
    scout_output_dir: Path = Field(default=REPO_ROOT / "outputs")
    scout_cache_enabled: bool = True

    # Public hosting (web UI). Off by default: the local UI behaves exactly as before.
    scout_public: bool = False                    # private history per visitor, run limits, no API docs
    scout_access_code: SecretStr | None = None    # when set, the web UI asks for it before anything else
    scout_session_secret: SecretStr | None = None  # signs visitor cookies; random per process if unset
    scout_runs_per_hour: int = 3                  # new runs per visitor (IP) per hour, public mode only
    scout_runs_per_day: int = 20                  # new runs across all visitors per day, public mode only
    scout_max_running: int = 2                    # runs going at once, public mode only

    def key_for(self, provider: str) -> SecretStr | None:
        return {
            "meta": self.model_api_key,
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "gemini": self.google_api_key,
            "openrouter": self.openrouter_api_key,
        }.get(provider)

    def __repr__(self) -> str:  # never print secrets
        return f"Settings(provider={self.scout_llm_provider}, source={self.scout_job_source})"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

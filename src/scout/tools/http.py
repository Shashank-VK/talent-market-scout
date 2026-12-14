"""Shared HTTP client for the job-source adapters (PRD §4.5 "Failure and retry behaviour", ADR-05).

One GET with: disk cache (valid bodies only) -> per-source throttle -> request -> status and
content-type checks before `.json()` -> the §4.5 retry table. Sleep and clocks are injectable so
tests run instantly. Credentials never enter the cache key.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

import httpx

from scout.constants import (
    CACHE_TTL_HOURS,
    HTTP_CONNECT_TIMEOUT_S,
    HTTP_READ_TIMEOUT_S,
    HTTP_RETRIES,
    RETRY_AFTER_CAP_S,
    THROTTLE_SECONDS,
)
from scout.settings import get_settings

logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines print full URLs

RATE_LIMIT_BACKOFF_S: tuple[float, ...] = (5.0, 10.0)   # 429 without Retry-After (§4.5)
TRANSIENT_BACKOFF_S: tuple[float, ...] = (1.0, 2.0)     # 5xx / timeout / network (§4.5)
MALFORMED_RETRY_S = 1.0
JITTER_S = 0.25

Validator = Callable[[Any], bool]
QuotaCheck = Callable[[httpx.Response], bool]

# ---- process-wide throttle (one slot per source) ------------------------------------
_throttle_lock = threading.Lock()
_last_request: dict[str, float] = {}


def reset_throttle() -> None:
    """Test hook: forget the last request time of every source."""
    with _throttle_lock:
        _last_request.clear()


def query_key(country: str, title: str, where: str | None, page: int, max_days_old: int,
              title_only: bool) -> str:
    """Normalised query key `country|title|where|page|days|title_only` (FetchRecord, §4.1)."""
    def norm(s: str | None) -> str:
        return re.sub(r"\s+", " ", (s or "").strip().lower())

    return f"{country}|{norm(title)}|{norm(where)}|{page}|{max_days_old}|{1 if title_only else 0}"


@dataclass
class HttpOutcome:
    ok: bool
    body: Any = None
    status: int | None = None
    error_code: str | None = None
    http_attempts: int = 0
    cached: bool = False
    headers: dict[str, str] = field(default_factory=dict)


class HttpClient:
    """GET-JSON client with cache, throttle and the §4.5 retry policy."""

    def __init__(self, source: str, *, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 rng: Callable[[], float] = random.random, client: httpx.Client | None = None) -> None:
        self.source = source
        self.sleep = sleep
        self.clock = clock
        self.wall = wall
        self.rng = rng
        self._client = client

    # ---- cache ---------------------------------------------------------------------
    def cache_path(self, cache_params: dict[str, Any]) -> Path:
        raw = json.dumps({"source": self.source, "params": cache_params}, sort_keys=True, default=str)
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return Path(get_settings().scout_cache_dir) / self.source / f"{key}.json"

    def _cache_read(self, cache_params: dict[str, Any], validator: Validator) -> Any | None:
        if not get_settings().scout_cache_enabled:
            return None
        path = self.cache_path(cache_params)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if self.wall() - float(entry.get("stored_at", 0)) > CACHE_TTL_HOURS * 3600:
            return None
        body = entry.get("body")
        return body if validator(body) else None

    def _cache_write(self, cache_params: dict[str, Any], body: Any) -> None:
        if not get_settings().scout_cache_enabled:
            return
        path = self.cache_path(cache_params)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"stored_at": self.wall(), "body": body}), encoding="utf-8")
        except OSError:
            pass  # a cache failure never fails the call

    # ---- throttle ------------------------------------------------------------------
    def _throttle(self) -> None:
        gap = THROTTLE_SECONDS.get(self.source, 1.0)
        with _throttle_lock:
            last = _last_request.get(self.source)
            now = self.clock()
            if last is not None:
                wait = min(gap, max(0.0, last + gap - now))  # capped: a clock swap can't stall
                if wait > 0:
                    self.sleep(wait)
            _last_request[self.source] = self.clock()

    # ---- request -------------------------------------------------------------------
    def _send(self, url: str, params: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        timeout = httpx.Timeout(HTTP_READ_TIMEOUT_S, connect=HTTP_CONNECT_TIMEOUT_S)
        if self._client is not None:
            return self._client.get(url, params=params, headers=headers, timeout=timeout)
        with httpx.Client(timeout=timeout) as c:
            return c.get(url, params=params, headers=headers)

    def _retry_after(self, resp: httpx.Response, attempt: int) -> float:
        raw = resp.headers.get("retry-after")
        if raw:
            try:
                return min(float(raw), RETRY_AFTER_CAP_S)
            except ValueError:
                try:
                    delta = parsedate_to_datetime(raw).timestamp() - self.wall()
                    return min(max(delta, 0.0), RETRY_AFTER_CAP_S)
                except (TypeError, ValueError):
                    pass
        return RATE_LIMIT_BACKOFF_S[min(attempt, len(RATE_LIMIT_BACKOFF_S) - 1)]

    def _transient_wait(self, attempt: int) -> float:
        return TRANSIENT_BACKOFF_S[min(attempt, len(TRANSIENT_BACKOFF_S) - 1)] + self.rng() * JITTER_S

    def get_json(self, url: str, *, params: dict[str, Any], headers: dict[str, str],
                 cache_params: dict[str, Any], validator: Validator,
                 quota_check: QuotaCheck | None = None) -> HttpOutcome:
        """Cache -> throttle -> GET -> checks -> retries. Only bodies passing `validator` are cached."""
        cached = self._cache_read(cache_params, validator)
        if cached is not None:
            return HttpOutcome(ok=True, body=cached, status=200, cached=True)

        attempts = transient_retries = malformed_retries = 0
        while True:
            self._throttle()
            attempts += 1
            try:
                resp = self._send(url, params, headers)
            except httpx.TimeoutException:
                code = "TIMEOUT"
            except httpx.TransportError:
                code = "NETWORK_ERROR"
            except httpx.HTTPError:          # decoding, redirects: never surface a URL with keys
                code = "NETWORK_ERROR"
            else:
                code, body = self._classify(resp, validator, quota_check)
                if code is None:
                    self._cache_write(cache_params, body)
                    return HttpOutcome(ok=True, body=body, status=resp.status_code,
                                       http_attempts=attempts, headers=dict(resp.headers))
                if code == "RATE_LIMITED" and transient_retries < HTTP_RETRIES:
                    self.sleep(self._retry_after(resp, transient_retries))
                    transient_retries += 1
                    continue
                if code == "UPSTREAM_ERROR" and transient_retries < HTTP_RETRIES:
                    self.sleep(self._transient_wait(transient_retries))
                    transient_retries += 1
                    continue
                if code == "_RETRY_MALFORMED":
                    if malformed_retries < 1:
                        self.sleep(MALFORMED_RETRY_S)
                        malformed_retries += 1
                        continue
                    code = "MALFORMED_RESPONSE"
                return HttpOutcome(ok=False, status=resp.status_code, error_code=code,
                                   http_attempts=attempts, headers=dict(resp.headers))
            # timeout / network
            if transient_retries < HTTP_RETRIES:
                self.sleep(self._transient_wait(transient_retries))
                transient_retries += 1
                continue
            return HttpOutcome(ok=False, error_code=code, http_attempts=attempts)

    @staticmethod
    def _classify(resp: httpx.Response, validator: Validator,
                  quota_check: QuotaCheck | None) -> tuple[str | None, Any]:
        """Map one response to (error_code | None, body). `_RETRY_MALFORMED` = HTML / bad JSON."""
        s = resp.status_code
        if s in (401, 403):
            return "AUTH_FAILED", None
        if s == 429:
            if quota_check is not None and quota_check(resp):
                return "QUOTA_EXHAUSTED", None
            return "RATE_LIMITED", None
        if s >= 500:
            return "UPSTREAM_ERROR", None
        if 400 <= s < 500:
            return "BAD_REQUEST", None
        if s != 200:
            return "UPSTREAM_ERROR", None
        if "json" not in resp.headers.get("content-type", "").lower():
            return "_RETRY_MALFORMED", None
        try:
            body = resp.json()
        except ValueError:
            return "_RETRY_MALFORMED", None
        if not validator(body):
            return "MALFORMED_RESPONSE", None
        return None, body

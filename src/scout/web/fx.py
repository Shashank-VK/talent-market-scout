"""Display-only currency conversion for the web brief (the brief itself is never converted).

Rates come from a public no-key endpoint; only the 3-letter base code is sent. Cached in memory
for 24 h. Any failure returns None and the page says conversion is unavailable.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

import httpx

URL = "https://open.er-api.com/v6/latest/{base}"
TTL_S = 24 * 3600
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_lock = threading.Lock()
CODE = re.compile(r"^[A-Z]{3}$")


def get_rates(base: str, *, client: httpx.Client | None = None) -> dict[str, Any] | None:
    base = (base or "").strip().upper()
    if not CODE.match(base):
        return None
    now = time.time()
    with _lock:
        hit = _cache.get(base)
        if hit and now - hit[0] < TTL_S:
            return hit[1]
    try:
        c = client or httpx.Client(timeout=8.0)
        try:
            r = c.get(URL.format(base=base))
        finally:
            if client is None:
                c.close()
        data = r.json()
        if r.status_code != 200 or data.get("result") != "success" or not isinstance(data.get("rates"), dict):
            return None
        out = {"base": base, "date": str(data.get("time_last_update_utc") or "")[:16],
               "rates": {k: float(v) for k, v in data["rates"].items() if CODE.match(k)}}
    except (httpx.HTTPError, ValueError, TypeError):
        return None
    with _lock:
        _cache[base] = (now, out)
    return out

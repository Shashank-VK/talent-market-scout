"""Protection for a publicly hosted web UI: access code, visitor cookies, run limits, headers.

Everything here is off unless configured, so `scout web` on your own machine behaves as before:
- `SCOUT_ACCESS_CODE` set: every `/api/*` call except `/api/auth` and `/api/config` needs a cookie
  that `/api/auth` gives out for the right code (compared in constant time, attempts limited).
- `SCOUT_PUBLIC=1`: each browser gets a signed visitor id and sees only its own runs; new runs are
  limited per visitor IP per hour, across everyone per day, and in how many run at once.
Cookies are HttpOnly, SameSite=Lax, and Secure when the request came over HTTPS.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from fastapi import Request
from fastapi.responses import JSONResponse, Response

VISITOR_COOKIE = "scout_vid"
ACCESS_COOKIE = "scout_ok"
OPEN_PATHS = {"/api/auth", "/api/config"}
AUTH_TRIES, AUTH_WINDOW_S = 8, 600
COOKIE_AGE_S = 7 * 24 * 3600

CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; connect-src 'self'; font-src 'self' data:; object-src 'none'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def client_ip(request: Request) -> str:
    """The visitor's address. Behind Render's proxy uvicorn runs with proxy headers on, so this is real."""
    return request.client.host if request.client else "unknown"


@dataclass
class Window:
    """Timestamps of events in a sliding window (thread-safe)."""

    seconds: float
    limit: int
    hits: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _trim(self, q: deque[float], now: float) -> None:
        while q and now - q[0] > self.seconds:
            q.popleft()

    def allowed(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self.lock:
            q = self.hits[key]
            self._trim(q, now)
            return len(q) < self.limit

    def add(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            q = self.hits[key]
            self._trim(q, now)
            q.append(now)


class Guard:
    def __init__(self, *, public: bool, access_code: str | None, secret: str | None,
                 runs_per_hour: int, runs_per_day: int, max_running: int) -> None:
        self.public = public
        self.code = access_code or None
        self.key = (secret or secrets.token_urlsafe(32)).encode()
        self.per_visitor = Window(3600, max(1, runs_per_hour))
        self.per_day = Window(86400, max(1, runs_per_day))
        self.max_running = max(1, max_running)
        self.auth_tries = Window(AUTH_WINDOW_S, AUTH_TRIES)

    @classmethod
    def from_settings(cls) -> Guard:
        from scout.settings import get_settings

        s = get_settings()
        code = s.scout_access_code.get_secret_value().strip() if s.scout_access_code else None
        secret = s.scout_session_secret.get_secret_value() if s.scout_session_secret else None
        return cls(public=s.scout_public, access_code=code, secret=secret, runs_per_hour=s.scout_runs_per_hour,
                   runs_per_day=s.scout_runs_per_day, max_running=s.scout_max_running)

    # ---- signed values ----------------------------------------------------------------
    def _sign(self, value: str) -> str:
        return hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()[:32]

    def _pack(self, value: str) -> str:
        return f"{value}.{self._sign(value)}"

    def _unpack(self, raw: str | None) -> str | None:
        if not raw or "." not in raw:
            return None
        value, sig = raw.rsplit(".", 1)
        return value if hmac.compare_digest(sig, self._sign(value)) else None

    def visitor(self, request: Request) -> str | None:
        return self._unpack(request.cookies.get(VISITOR_COOKIE))

    def has_access(self, request: Request) -> bool:
        if not self.code:
            return True
        vid = self.visitor(request)
        return bool(vid) and self._unpack(request.cookies.get(ACCESS_COOKIE)) == f"ok:{vid}"

    def check_code(self, given: str) -> bool:
        return bool(self.code) and hmac.compare_digest(given.strip().encode(), self.code.encode())

    def set_cookie(self, request: Request, response: Response, name: str, value: str) -> None:
        response.set_cookie(name, self._pack(value), max_age=COOKIE_AGE_S, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https", path="/")

    def grant(self, request: Request, response: Response, vid: str) -> None:
        self.set_cookie(request, response, ACCESS_COOKIE, f"ok:{vid}")

    # ---- run limits ---------------------------------------------------------------------
    def run_refusal(self, ip: str, running: int) -> str | None:
        """Why a new run can't start now, or None. Only enforced in public mode."""
        if not self.public:
            return None
        if running >= self.max_running:
            return "The agent is busy with other research right now. Please try again in a couple of minutes."
        if not self.per_day.allowed("all"):
            return "Today's limit of new research runs has been reached. The sample briefs are in the sidebar."
        if not self.per_visitor.allowed(ip):
            return "You've started the maximum number of runs for this hour. Please try again later."
        return None

    def count_run(self, ip: str) -> None:
        if self.public:
            self.per_day.add("all")
            self.per_visitor.add(ip)


def install(app, guard: Guard) -> None:
    """Visitor cookie, access check and security headers for every request."""

    @app.middleware("http")
    async def protect(request: Request, call_next):
        path = request.url.path
        vid = guard.visitor(request)
        new_vid = None
        if vid is None:
            vid = new_vid = secrets.token_urlsafe(16)
        request.state.visitor = vid
        if path.startswith("/api/") and path not in OPEN_PATHS and not guard.has_access(request):
            response: Response = JSONResponse({"detail": "access_code_required"}, status_code=401)
        else:
            response = await call_next(request)
        if new_vid:
            guard.set_cookie(request, response, VISITOR_COOKIE, new_vid)
        h = response.headers
        h["X-Content-Type-Options"] = "nosniff"
        h["X-Frame-Options"] = "DENY"
        h["Referrer-Policy"] = "no-referrer"
        h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=()"
        h["Cross-Origin-Opener-Policy"] = "same-origin"
        h["Content-Security-Policy"] = CSP
        if request.url.scheme == "https":
            h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if path.startswith("/api/"):
            h["Cache-Control"] = "no-store"
        return response

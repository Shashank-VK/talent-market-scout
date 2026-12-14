"""Hosted-demo protection: access code, private history per visitor, run limits, headers. Offline."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from harness import FakeSource, ScenarioLLM

from scout import llm
from scout.tools import sources
from scout.web.app import create_app
from scout.web.guard import AUTH_TRIES, Guard, Window


def _app(*, public=False, code=None, per_hour=3, per_day=20, running=2, src=None):
    llm.set_model_factory(lambda role, node, fallback: ScenarioLLM())
    sources.set_job_source(src or FakeSource())
    guard = Guard(public=public, access_code=code, secret="test-secret", runs_per_hour=per_hour,
                  runs_per_day=per_day, max_running=running)
    return create_app(guard=guard)


def _wait(c: TestClient, rid: str, timeout=60.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        s = c.get(f"/api/runs/{rid}").json()
        if s["state"] in ("paused", "done", "error"):
            return s
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_local_default_is_open_and_unchanged():
    c = TestClient(_app())
    assert c.get("/api/config").json() == {"public": False, "needs_code": False}
    assert c.get("/api/history").status_code == 200
    assert c.get("/docs").status_code == 200            # API docs stay on locally


def test_security_headers_on_every_response():
    c = TestClient(_app())
    for path in ("/", "/api/history"):
        h = c.get(path).headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in h["content-security-policy"]
        assert h["referrer-policy"] == "no-referrer"
    assert c.get("/api/history").headers["cache-control"] == "no-store"
    assert "strict-transport-security" not in c.get("/").headers          # plain http locally
    hs = TestClient(_app(), base_url="https://testserver").get("/").headers
    assert hs["strict-transport-security"].startswith("max-age=")


def test_access_code_gates_the_api_but_not_the_page():
    c = TestClient(_app(code="open-sesame"))
    assert c.get("/").status_code == 200                                 # the page loads, then asks
    assert c.get("/api/config").json()["needs_code"] is True
    r = c.get("/api/history")
    assert r.status_code == 401 and r.json()["detail"] == "access_code_required"
    assert c.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).status_code == 401
    assert c.post("/api/auth", json={"code": "wrong"}).status_code == 401
    assert c.post("/api/auth", json={"code": "open-sesame"}).json() == {"ok": "granted"}
    assert c.get("/api/history").status_code == 200
    assert c.get("/api/config").json()["needs_code"] is False
    other = TestClient(c.app)                                            # a new browser has no access
    assert other.get("/api/history").status_code == 401


def test_access_cookie_cannot_be_forged_or_moved():
    app = _app(code="open-sesame")
    a = TestClient(app)
    a.post("/api/auth", json={"code": "open-sesame"})
    stolen_ok = a.cookies.get("scout_ok")
    b = TestClient(app)
    b.get("/api/config")                                                 # b gets its own visitor id
    b.cookies.set("scout_ok", stolen_ok)                                 # tied to a's visitor id: useless
    assert b.get("/api/history").status_code == 401
    b.cookies.set("scout_ok", "ok:anything.deadbeef")
    assert b.get("/api/history").status_code == 401


def test_code_guessing_is_limited():
    c = TestClient(_app(code="open-sesame"))
    codes = [c.post("/api/auth", json={"code": f"guess{i}"}).status_code for i in range(AUTH_TRIES + 2)]
    assert codes[:AUTH_TRIES] == [401] * AUTH_TRIES and codes[-1] == 429
    assert c.post("/api/auth", json={"code": "open-sesame"}).status_code == 429   # even the right one, for now


def test_public_mode_hides_api_docs():
    c = TestClient(_app(public=True))
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_public_history_is_private_per_visitor_and_shows_samples():
    app = _app(public=True)
    a, b = TestClient(app), TestClient(app)
    rid = a.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    s = _wait(a, rid)
    assert s["state"] == "done"
    assert any(h["id"] == rid for h in a.get("/api/history").json())
    hist_b = b.get("/api/history").json()
    assert all(h["id"] != rid for h in hist_b)
    assert b.get(f"/api/runs/{rid}").status_code == 404
    assert b.post(f"/api/runs/{rid}/stop").status_code == 404
    assert b.get(f"/api/runs/{rid}/files/md").status_code == 404
    samples = [h for h in hist_b if h["id"].startswith("sample-")]
    assert len(samples) == 2 and all(h["title"].startswith("Sample · ") for h in samples)
    sv = b.get(f"/api/runs/{samples[0]['id']}").json()
    assert sv["state"] == "done" and sv["result"]["brief"]["outlook"]["label"]
    pdf = b.get(f"/api/runs/{samples[0]['id']}/files/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    # after a restart, the saved run still belongs only to its visitor
    fresh = create_app(guard=app.state.guard)
    a2, b2 = TestClient(fresh), TestClient(fresh)
    a2.cookies.update(a.cookies)
    b2.cookies.update(b.cookies)
    assert a2.get(f"/api/runs/{rid}").json()["state"] == "done"
    assert b2.get(f"/api/runs/{rid}").status_code == 404


def test_public_run_limits():
    c = TestClient(_app(public=True, per_hour=1))
    first = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert first.status_code == 200
    r = c.post("/api/runs", json={"request": "Data Analyst, Pune"})
    assert r.status_code == 429 and "this hour" in r.json()["detail"]
    _wait(c, first.json()["id"])
    d = TestClient(_app(public=True, per_hour=5, per_day=1))
    rid = d.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    assert "Today's limit" in d.post("/api/runs", json={"request": "Data Analyst, Pune"}).json()["detail"]
    _wait(d, rid)


def test_public_busy_when_too_many_running():
    gate = threading.Event()

    class SlowSource(FakeSource):
        def search(self, query, pass_no):
            gate.wait(5)
            return super().search(query, pass_no)

    c = TestClient(_app(public=True, running=1, src=SlowSource()))
    first = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    try:
        assert first.status_code == 200
        r = c.post("/api/runs", json={"request": "Data Analyst, Pune"})
        assert r.status_code == 429 and "busy" in r.json()["detail"]
    finally:
        gate.set()
    _wait(c, first.json()["id"])


def test_window_slides():
    w = Window(10, 2)
    w.add("k", 0)
    w.add("k", 1)
    assert not w.allowed("k", 5)
    assert w.allowed("k", 10.5)


def test_limits_off_locally():
    g = Guard(public=False, access_code=None, secret="s", runs_per_hour=1, runs_per_day=1, max_running=1)
    g.count_run("ip")
    assert g.run_refusal("ip", running=5) is None

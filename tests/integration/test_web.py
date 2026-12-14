"""Web UI API, offline: clear run straight through, and pause → answer → resume on the same thread."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient  # noqa: E402
from harness import FakeSource, ScenarioLLM  # noqa: E402

from scout import llm  # noqa: E402
from scout.schemas import IntakeParse, PlanDraft, ResolvedRequest  # noqa: E402
from scout.tools import sources  # noqa: E402
from scout.web.app import create_app  # noqa: E402


def _client(model: ScenarioLLM, src: FakeSource) -> TestClient:
    llm.set_model_factory(lambda role, node, fallback: model)
    sources.set_job_source(src)
    return TestClient(create_app())


def _wait(c: TestClient, rid: str, until=("paused", "done", "error"), timeout=60.0) -> dict:
    lines: list[str] = []
    since, end = 0, time.time() + timeout
    while time.time() < end:
        s = c.get(f"/api/runs/{rid}", params={"since": since}).json()
        lines += s["lines"]
        since = s["next"]
        if s["state"] in until:
            s["all_lines"] = lines
            return s
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_web_index_served():
    c = _client(ScenarioLLM(), FakeSource())
    r = c.get("/")
    assert r.status_code == 200 and "Talent Market Scout" in r.text


def test_web_clear_run_returns_formatted_brief_and_files():
    c = _client(ScenarioLLM(), FakeSource())
    rid = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    s = _wait(c, rid)
    assert s["state"] == "done", s
    b = s["result"]["brief"]
    assert b["outlook"]["label"] in ("Favourable", "Competitive", "Hard to fill")
    assert b["key_numbers"] and all(isinstance(k["text"], str) for k in b["key_numbers"])
    assert any("Screened" in line for line in s["all_lines"])
    md = c.get(s["result"]["files"]["md"])
    assert md.status_code == 200 and md.text.startswith("# Talent market brief")


def test_web_pause_answer_resume_same_thread():
    model = ScenarioLLM(intake=IntakeParse(role="Engineer", location="Texas", country="us"),
                        resolved=ResolvedRequest(role="Software Engineer", location="Austin, TX", country="us"),
                        plan=PlanDraft(title_variants=["Software Engineer"]))
    c = _client(model, FakeSource(city="Austin", region="Texas", country_code="US"))
    rid = c.post("/api/runs", json={"request": "Engineer, Texas"}).json()["id"]
    s = _wait(c, rid)
    assert s["state"] == "paused" and s["interrupt"]["questions"]
    intr = s["interrupt"]
    answers = {q["id"]: ("Austin" if i == 0 else "software") for i, q in enumerate(intr["questions"])}
    r = c.post(f"/api/runs/{rid}/resume", json={"nonce": intr["nonce"], "action": "answer", "answers": answers})
    assert r.status_code == 200
    assert c.post(f"/api/runs/{rid}/resume", json={"nonce": intr["nonce"]}).status_code == 409
    s = _wait(c, rid, until=("done", "error"))
    assert s["state"] == "done", s
    assert s["result"]["brief"]["notes"]["qa"]


def test_web_rejects_empty_and_unknown():
    c = _client(ScenarioLLM(), FakeSource())
    assert c.post("/api/runs", json={"request": ""}).status_code == 422
    assert c.get("/api/runs/nope").status_code == 404


def test_web_history_lists_saved_and_live_runs():
    c = _client(ScenarioLLM(), FakeSource())
    rid = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    _wait(c, rid)
    hist = c.get("/api/history").json()
    assert any(h["id"] == rid and h["title"] == "Data Analyst · Bangalore" for h in hist)   # content, not typed text
    fresh = TestClient(create_app())          # "restart": the finished run is read back from outputs/
    s = fresh.get(f"/api/runs/{rid}").json()
    assert s["state"] == "done" and s["result"]["brief"]["outlook"]["label"]
    assert any(h["id"] == rid for h in fresh.get("/api/history").json())


def test_web_title_progress_and_steps_survive_restart():
    c = _client(ScenarioLLM(), FakeSource())
    rid = c.post("/api/runs", json={"request": "data analyst bangalore pls"}).json()["id"]
    seen_pct: list[float] = []
    end = time.time() + 60
    while time.time() < end:
        s = c.get(f"/api/runs/{rid}").json()
        if s.get("progress"):
            seen_pct.append(s["progress"]["pct"])
            assert s["progress"]["stage"] and s["progress"]["label"]
        if s["state"] != "running":
            break
        time.sleep(0.02)
    assert s["state"] == "done" and s["progress"] is None
    assert seen_pct == sorted(seen_pct)                        # the bar never moves backwards
    assert s["title"] == "Data Analyst · Bangalore" and s["request"] == "data analyst bangalore pls"
    b = s["result"]["brief"]
    assert "p25_raw" in (b["recommendations"]["band"] or {"p25_raw": None})
    assert isinstance(b["seniority_mix"], list)
    fresh = TestClient(create_app())
    saved = fresh.get(f"/api/runs/{rid}").json()
    assert saved["lines"] and saved["title"] == "Data Analyst · Bangalore"


def test_web_stop_ends_a_running_run():
    import threading

    gate = threading.Event()

    class SlowSource(FakeSource):
        def search(self, query, pass_no):
            gate.wait(5)
            return super().search(query, pass_no)

    c = _client(ScenarioLLM(), SlowSource())
    rid = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    assert c.post(f"/api/runs/{rid}/stop").json() == {"ok": "stopping"}
    s = c.get(f"/api/runs/{rid}").json()
    # either still finishing its current step, or already stopped at the next step boundary
    assert s["stopping"] is True or (s["state"] == "done" and s["result"]["status"] == "stopped")
    gate.set()
    s = _wait(c, rid)
    assert s["state"] == "done" and s["result"]["status"] == "stopped"
    assert c.post(f"/api/runs/{rid}/stop").status_code == 409


def test_web_widen_question_pauses_and_keep_continues():
    model = ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Hubballi", country="in",
                                           parent_region="Karnataka"))
    c = _client(model, FakeSource(per_call=lambda q, p: 2, city="Hubballi", region="Karnataka"))
    rid = c.post("/api/runs", json={"request": "Data Analyst, Hubballi"}).json()["id"]
    s = _wait(c, rid)
    assert s["state"] == "paused" and s["interrupt"]["kind"] == "widen_area"
    r = c.post(f"/api/runs/{rid}/resume", json={"nonce": s["interrupt"]["nonce"], "action": "skip"})
    assert r.status_code == 200
    s = _wait(c, rid)
    assert s["state"] == "done" and s["result"]["brief"]["scope"]["widened"] is False
    assert s["qa"][-1]["kind"] == "widen_area" and s["qa"][-1]["a"] == "No, keep it here"


def test_web_fx_endpoint(monkeypatch):
    c = _client(ScenarioLLM(), FakeSource())
    monkeypatch.setattr("scout.web.fx.get_rates",
                        lambda base: {"base": base, "date": "Mon, 14 Dec 2026", "rates": {"USD": 0.012}}
                        if base == "INR" else None)
    assert c.get("/api/fx", params={"base": "INR"}).json()["rates"]["USD"] == 0.012
    assert c.get("/api/fx", params={"base": "XXX"}).status_code == 503


def test_fx_get_rates_validates_and_caches():
    import httpx

    from scout.web import fx

    fx._cache.clear()
    calls = []

    def handler(req):
        calls.append(str(req.url))
        return httpx.Response(200, json={"result": "success", "time_last_update_utc": "Mon, 14 Dec 2026 00:00",
                                         "rates": {"USD": 0.012, "EUR": 0.011, "bad": 1}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fx.get_rates("inr", client=client)["rates"] == {"USD": 0.012, "EUR": 0.011}
    assert fx.get_rates("INR", client=client)["base"] == "INR" and len(calls) == 1      # cached
    assert fx.get_rates("12$", client=client) is None and len(calls) == 1               # never sent
    failing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500, json={})))
    assert fx.get_rates("GBP", client=failing) is None


def test_web_review_plan_pause_edit_then_done():
    model = ScenarioLLM(plan=PlanDraft(title_variants=["Data Analyst"]))
    c = _client(model, FakeSource())
    rid = c.post("/api/runs", json={"request": "Data Analyst, Bangalore", "review_plan": True}).json()["id"]
    s = _wait(c, rid)
    assert s["state"] == "paused" and s["interrupt"]["kind"] == "plan_review"
    assert len(s["interrupt"]["questions"]) == 3
    r = c.post(f"/api/runs/{rid}/resume", json={"nonce": s["interrupt"]["nonce"], "action": "answer",
                                                 "answers": {"q1": "Data Engineer"}})
    assert r.status_code == 200
    s = _wait(c, rid, until=("done", "error"))
    assert s["state"] == "done", s
    assert any(x["kind"] == "plan_review" for x in s["qa"])

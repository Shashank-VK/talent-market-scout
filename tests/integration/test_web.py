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
    assert any(h["id"] == rid and h["title"] == "Data Analyst, Bangalore" for h in hist)
    fresh = TestClient(create_app())          # "restart": the finished run is read back from outputs/
    s = fresh.get(f"/api/runs/{rid}").json()
    assert s["state"] == "done" and s["result"]["brief"]["outlook"]["label"]
    assert any(h["id"] == rid for h in fresh.get("/api/history").json())

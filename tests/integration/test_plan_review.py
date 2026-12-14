"""Second pause (opt-in): approve or edit the search plan before any fetch."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import FakeSource, ScenarioLLM  # noqa: E402
from langgraph.types import Command  # noqa: E402

from scout import llm  # noqa: E402
from scout.graph import build_graph, run_config  # noqa: E402
from scout.nodes.plan import apply_plan_edits, plan_question  # noqa: E402
from scout.schemas import PlanDraft, SearchPlan  # noqa: E402
from scout.tools import sources  # noqa: E402


def _plan(**kw) -> SearchPlan:
    base = dict(title_variants=["Data Analyst", "Business Analyst"], location="Bangalore", date_range=60,
                target_postings=60, country="in")
    return SearchPlan(**{**base, **kw})


def _start(src: FakeSource, model: ScenarioLLM | None = None):
    llm.set_model_factory(lambda role, node, fb: model or ScenarioLLM(plan=PlanDraft(title_variants=["Data Analyst"])))
    sources.set_job_source(src)
    g, cfg = build_graph(), run_config("rp1")
    for _ in g.stream({"user_request": "Data Analyst, Bangalore", "review_plan": True}, cfg,
                      stream_mode=["updates", "custom"]):
        pass
    return g, cfg, g.get_state(cfg)


def _resume(g, cfg, payload):
    for _ in g.stream(Command(resume=payload), cfg, stream_mode=["updates", "custom"]):
        pass
    return g.get_state(cfg)


def test_apply_edits_titles_area_window():
    p, changes = apply_plan_edits(_plan(), {"q1": "Data Scientist; ML Engineer", "q2": "Pune", "q3": "30 days"})
    assert p.title_variants == ["Data Scientist", "ML Engineer"]
    assert p.location == "Pune" and p.date_range == 30
    assert len(changes) == 3


def test_apply_edits_ignores_blank_same_and_bad_window():
    plan = _plan()
    p, changes = apply_plan_edits(plan, {"q1": "  ", "q2": "bangalore", "q3": "365 days"})
    assert p == plan and changes == []


def test_plan_question_shows_the_plan():
    q = plan_question({"thread_id": "t"}, _plan())
    assert q.kind == "plan_review" and q.nonce == "t:plan:1"
    assert "Data Analyst; Business Analyst" in q.questions[0].text
    assert "Bangalore" in q.questions[1].text and "60 days" in q.questions[2].text


def test_pauses_before_any_fetch_then_approve_runs():
    src = FakeSource()
    g, cfg, snap = _start(src)
    assert snap.interrupts and snap.interrupts[0].value["kind"] == "plan_review"
    assert not snap.values.get("fetch_log")            # nothing fetched before approval
    snap = _resume(g, cfg, {"nonce": snap.interrupts[0].value["nonce"], "action": "skip"})
    v = snap.values
    assert v["execution_status"] in ("completed", "completed_with_warnings")
    assert v["plan_reviewed"] and v["search_plans_used"][0].title_variants == ["Data Analyst"]


def test_edit_changes_the_plan_used_by_fetch():
    g, cfg, snap = _start(FakeSource())
    nonce = snap.interrupts[0].value["nonce"]
    snap = _resume(g, cfg, {"nonce": nonce, "action": "answer", "answers": {"q1": "Data Engineer", "q3": "30"}})
    v = snap.values
    used = v["search_plans_used"]
    assert used[1].title_variants == ["Data Engineer"] and used[1].date_range == 30
    assert any(w.code == "PLAN_EDITED" for w in v["warnings"])
    assert any("Data Engineer" in str(m.content) for m in v["messages"])


def test_cancel_ends_without_fetching():
    g, cfg, snap = _start(FakeSource())
    snap = _resume(g, cfg, {"nonce": snap.interrupts[0].value["nonce"], "action": "cancel"})
    v = snap.values
    assert v["execution_status"] == "cancelled" and not v.get("fetch_log") and not v.get("market_brief")


def test_without_flag_no_plan_pause():
    llm.set_model_factory(lambda role, node, fb: ScenarioLLM())
    sources.set_job_source(FakeSource())
    g, cfg = build_graph(), run_config("rp2")
    for _ in g.stream({"user_request": "Data Analyst, Bangalore"}, cfg, stream_mode=["updates", "custom"]):
        pass
    assert not g.get_state(cfg).interrupts

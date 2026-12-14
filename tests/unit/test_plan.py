"""UT-PLAN-01…03 (plan_search) and UT-BRD-01…03 (broaden_search)."""

from __future__ import annotations

import pytest
from fakes import FakeLLM, make_factory, make_label, make_posting

from scout import llm
from scout.constants import BROADEN_WINDOW_DAYS, FIRST_PASS_WINDOW_DAYS, MAX_TITLE_VARIANTS, TARGET_POSTINGS
from scout.nodes.plan import broaden_search, build_plan, plan_search
from scout.schemas import PlanDraft, SearchPlan

BASE = {"role": "Data Analyst", "location": "Bangalore", "country": "in"}


@pytest.fixture
def answer(monkeypatch):
    """Answer the 'widen the area?' interrupt: answer("yes") / answer("no") / answer(None) = skip."""
    asked: list[dict] = []

    def set_reply(text, action="answer"):
        def fake_interrupt(payload):
            asked.append(payload)
            if text is None:
                return {"nonce": payload["nonce"], "action": "skip", "answers": {}}
            return {"nonce": payload["nonce"], "action": action, "answers": {"q1": text}}
        monkeypatch.setattr("scout.nodes.plan.interrupt", fake_interrupt)
        return asked
    return set_reply


def _install(*responses):
    model = FakeLLM(list(responses), name="planner")
    llm.set_model_factory(make_factory({}, default=model))
    return model


# ---- plan_search ---------------------------------------------------------------------------
def test_ut_plan_01_target_is_constant_whatever_the_llm_says():
    _install({"title_variants": ["Data Analyst", "BI Analyst"], "alternate_titles": [],
              "target_postings": 5, "date_range": 7})
    out = plan_search(dict(BASE))
    plan = out["search_plan"]
    assert plan.target_postings == TARGET_POSTINGS
    assert plan.date_range == FIRST_PASS_WINDOW_DAYS
    assert plan.location == "Bangalore" and plan.country == "in" and plan.title_only is True
    assert out["search_plans_used"] == [plan]
    assert out["models_used"] == ["planner"]
    assert "messages" not in out


def test_ut_plan_02_variants_clamped_unique_role_first():
    long = "Senior Data Analyst for Enterprise Reporting and Business Intelligence Platforms Team"
    _install(PlanDraft(title_variants=["business data analyst", "Business Data Analyst", long, "data analyst"],
                       alternate_titles=["Data Analyst", "MIS Analyst", "Reporting Analyst"]))
    plan = plan_search(dict(BASE))["search_plan"]
    v = plan.title_variants
    assert v[0] == "Data Analyst"
    assert 1 <= len(v) <= MAX_TITLE_VARIANTS
    assert len({x.casefold() for x in v}) == len(v)
    assert all(len(x) <= 60 for x in v)
    assert "MIS Analyst" in plan.alternate_titles
    assert all(a.casefold() not in {x.casefold() for x in v} for a in plan.alternate_titles)


def test_ut_plan_03_fallback_plan_when_llm_fails():
    _install({"title_variants": []}, {"title_variants": []}, RuntimeError("down"))
    out = plan_search(dict(BASE))
    plan = out["search_plan"]
    assert plan.title_variants == ["Data Analyst"]
    assert plan.date_range == FIRST_PASS_WINDOW_DAYS and plan.target_postings == TARGET_POSTINGS
    assert plan.location == "Bangalore"
    assert any(w.code == "PLAN_FALLBACK" for w in out["warnings"])


# ---- broaden_search ------------------------------------------------------------------------
def _plan(**kw) -> SearchPlan:
    base = build_plan("Data Analyst", PlanDraft(title_variants=["Data Analyst", "BI Analyst"],
                                                alternate_titles=["MIS Analyst", "Reporting Analyst",
                                                                  "Insights Analyst"]),
                      "Bangalore", "in")
    return base.model_copy(update=kw)


def test_ut_brd_01_level1_adds_alternates_widens_window_no_message():
    state = {**BASE, "search_plan": _plan(), "broaden_attempts": 0, "search_attempt": 1,
             "fetch_turns_this_pass": 4}
    out = broaden_search(state)
    plan = out["search_plan"]
    assert plan.title_variants == ["Data Analyst", "BI Analyst", "MIS Analyst", "Reporting Analyst"]
    assert plan.title_only is False and plan.date_range == BROADEN_WINDOW_DAYS
    assert plan.broaden_level == 1 and plan.location == "Bangalore"
    assert out["broaden_attempts"] == 1 and out["search_attempt"] == 2
    assert out["fetch_turns_this_pass"] == 0
    assert out["search_plans_used"] == [plan]
    assert "messages" not in out


def test_ut_brd_01b_level1_deterministic_variants_without_alternates():
    plan = build_plan("Senior Software Developer", None, "Austin", "us")
    out = broaden_search({"role": "Senior Software Developer", "country": "us", "search_plan": plan})
    v = out["search_plan"].title_variants
    assert v[0] == "Senior Software Developer"
    assert "Software Developer" in v and "Software Engineer" in v
    assert len(v) <= MAX_TITLE_VARIANTS + 2


def _level2_state(**kw):
    p = {
        "a": make_posting("a", location_area=["IN", "Karnataka", "Bengaluru"]),
        "b": make_posting("b", location_area=["IN", "Karnataka", "Mysuru"]),
        "c": make_posting("c", location_area=["IN", "Maharashtra", "Pune"]),
        "d": make_posting("d", location_area=["IN", "Maharashtra", "Mumbai"]),
        "e": make_posting("e", location_area=["IN", "Maharashtra", "Nagpur"]),
    }
    unique = {x.id: x for x in p.values()}
    results = {"job-a": make_label("P01"), "job-b": make_label("P02"),
               "job-c": make_label("P03", relevance="irrelevant"),
               "job-d": make_label("P04", relevance="adjacent"), "job-e": make_label("P05", relevance="irrelevant")}
    state = {**BASE, "location": "Hubballi", "search_plan": _plan(location="Hubballi", broaden_level=1,
                                                                  title_only=False, date_range=90),
             "broaden_attempts": 1, "search_attempt": 2, "unique_postings": unique, "batch_results": results,
             "confidence_cap": "High"}
    state.update(kw)
    return state


def test_ut_brd_02_level2_region_from_relevant_postings(answer):
    answer("yes")
    out = broaden_search(_level2_state())
    plan = out["search_plan"]
    assert plan.location == "Karnataka"        # Maharashtra has more postings, but none relevant
    assert plan.widened_from == "Hubballi" and plan.broaden_level == 2 and plan.date_range == 90
    assert out["confidence_cap"] == "Medium"
    assert out["broaden_attempts"] == 2 and out["search_attempt"] == 3 and out["fetch_turns_this_pass"] == 0
    assert any(w.code == "GEO_WIDENED" for w in out["warnings"])
    assert "messages" not in out


def test_ut_brd_02b_level2_parent_region_then_country(answer):
    answer("yes")
    out = broaden_search(_level2_state(batch_results={}, parent_region="Karnataka"))
    assert out["search_plan"].location == "Karnataka"
    assert any("Karnataka" in a for a in out["assumptions_made"])

    out = broaden_search(_level2_state(batch_results={}, parent_region=None))
    assert out["search_plan"].location is None
    assert out["search_plan"].widened_from == "Hubballi"
    assert any(w.code == "GEO_WIDENED_TO_COUNTRY" for w in out["warnings"])
    assert out["confidence_cap"] == "Medium"


def test_ut_brd_02c_region_level_request_widens_to_country(answer):
    answer("yes")
    state = _level2_state(location="Karnataka", search_plan=_plan(location="Karnataka", broaden_level=1))
    out = broaden_search(state)
    assert out["search_plan"].location is None
    assert any(w.code == "GEO_WIDENED_TO_COUNTRY" for w in out["warnings"])

    state = _level2_state(search_plan=_plan(location=None, broaden_level=1))
    out = broaden_search(state)
    assert out["search_plan"].location is None


def test_ut_brd_03_cap_never_raised_and_no_message(answer):
    answer("yes")
    out = broaden_search(_level2_state(confidence_cap="Low"))
    assert out["confidence_cap"] == "Low"
    assert "messages" not in out


def test_ut_brd_04_area_is_never_widened_without_asking(answer):
    asked = answer("no")
    out = broaden_search(_level2_state(relevant_count=7))
    assert len(asked) == 1 and asked[0]["kind"] == "widen_area"
    q = asked[0]["questions"][0]
    assert "only 7" in q["text"] and "Karnataka" in q["text"] and "Hubballi" in q["default_assumption"]
    assert out["widen_declined"] is True and "search_plan" not in out
    assert any(w.code == "AREA_KEPT" for w in out["warnings"])
    assert not any(w.code.startswith("GEO_WIDENED") for w in out["warnings"])


def test_ut_brd_04b_skip_keeps_area_and_yes_variants_widen(answer):
    answer(None)
    assert broaden_search(_level2_state())["widen_declined"] is True
    for reply in ("Yes, search all of Karnataka", "ok", "karnataka please"):
        answer(reply)
        assert broaden_search(_level2_state())["search_plan"].location == "Karnataka"
    answer("No, keep Hubballi only")
    assert broaden_search(_level2_state())["widen_declined"] is True


def test_ut_brd_04c_cancel_ends_the_run(answer):
    answer("", action="cancel")
    assert broaden_search(_level2_state())["execution_status"] == "cancelled"


def test_ut_brd_04d_country_wide_search_asks_nothing(answer):
    asked = answer("yes")
    out = broaden_search(_level2_state(search_plan=_plan(location=None, broaden_level=1)))
    assert asked == [] and out["search_plan"].broaden_level == 2

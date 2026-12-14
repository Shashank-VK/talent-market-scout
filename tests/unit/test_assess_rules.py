"""UT-ASM-01…13: assess_request rules, the remote exemption, the collision filter and the backstop (PRD §4.2 N2)."""

from __future__ import annotations

import pytest

from scout.nodes.assess import (
    R_C1,
    R_L0,
    R_L1,
    R_L2,
    R_L3,
    R_T1,
    R_X0,
    R_X1,
    R_X2,
    Finding,
    assess_request,
    build_questions,
)
from scout.schemas import ClarificationCheck, ClarifyingQuestion

CLEAR = ClarificationCheck(needs_clarification=False)


def st(**kw):
    base = dict(user_request="x", role="Data Analyst", location="Bangalore", country="in",
                country_resolution="alias", work_mode=None, seniority=None, not_a_job=False,
                multiple_roles=False, contradictions=[], clarification_attempts=0,
                assumptions_made=[], confidence_cap="High", execution_status="running")
    base.update(kw)
    return base


def reasons(out):
    return out["ambiguity_reasons"]


# ---- one per rule ---------------------------------------------------------------------
def test_ut_asm_01_not_a_job_short_circuits(fake_llm):
    out = assess_request(st(role=None, location=None, country=None, not_a_job=True, user_request="tell me a joke"))
    assert out["is_ambiguous"] and reasons(out) == [R_X0]
    assert len(out["clarifying_questions"]) == 1
    assert fake_llm.calls == []          # first pass asks first (FR-10), no LLM call


def test_ut_asm_02_multiple_roles(fake_llm):
    out = assess_request(st(role="Data Analyst", location="Pune", multiple_roles=True))
    assert reasons(out) == [R_X1]


def test_ut_asm_03_unsupported_country_offers_nearest_markets(fake_llm):
    out = assess_request(st(role="Recruiter", location="Dubai", country=None, country_resolution="unresolved"))
    assert reasons(out) == [R_C1]
    q = out["clarifying_questions"][0]
    assert "United Arab Emirates" in q.text
    assert "United Kingdom" in q.options and "End the run" in q.options


def test_ut_asm_04_unknown_country_unresolved(fake_llm):
    out = assess_request(st(role="Data Analyst", location="Atlantis", country=None, country_resolution="unresolved"))
    assert reasons(out) == [R_C1]


def test_ut_asm_05_missing_location(fake_llm):
    out = assess_request(st(role="Data Analyst", location=None, country=None))
    assert reasons(out) == [R_L0]


def test_ut_asm_06_region_only_location(fake_llm):
    out = assess_request(st(role="Data Scientist", location="Texas", country="us"))
    assert reasons(out) == [R_L1]
    q = out["clarifying_questions"][0]
    assert "Austin" in q.text and q.default_assumption == "Search all of Texas"


def test_ut_asm_07_ambiguous_city_options_filtered_to_supported(fake_llm):
    out = assess_request(st(role="Data Analyst", location="Cambridge", country=None, country_resolution="unresolved"))
    assert reasons(out) == [R_L2]
    q = out["clarifying_questions"][0]
    assert q.options == ["Cambridge, United Kingdom", "Cambridge, Massachusetts, United States"]


def test_ut_asm_07b_kingston_drops_unsupported_candidate(fake_llm):
    out = assess_request(st(role="Data Analyst", location="Kingston", country=None))
    q = out["clarifying_questions"][0]
    assert q.reason_code == R_L2 and not any("Jamaica" in o for o in q.options)


def test_ut_asm_08_remote_without_country(fake_llm):
    out = assess_request(st(role="Backend Engineer", location=None, country=None, work_mode="remote"))
    assert reasons(out) == [R_L3]
    out = assess_request(st(role="Backend Engineer", location="Remote", country=None, work_mode="remote"))
    assert reasons(out) == [R_L3]


def test_ut_asm_09_umbrella_title(fake_llm):
    out = assess_request(st(role="Senior Engineer", location="Bangalore", country="in"))
    assert reasons(out) == [R_T1]
    assert "Software" in out["clarifying_questions"][0].options


def test_ut_asm_10_clear_request_fires_nothing_and_backstop_agrees(fake_llm):
    fake_llm.responses = [CLEAR]
    out = assess_request(st())
    assert out["is_ambiguous"] is False and out["clarifying_questions"] == []
    assert len(fake_llm.calls) == 1 and out["models_used"] == ["fake-model"]


def test_ut_asm_11_remote_us_exemption(fake_llm):
    fake_llm.responses = [CLEAR]
    out = assess_request(st(role="Backend Engineer", location="US", country="us", work_mode="remote"))
    assert out["is_ambiguous"] is False


def test_ut_asm_12_contradiction(fake_llm):
    out = assess_request(st(role="VP of Sales", location="Austin", country="us",
                            contradictions=["remote and onsite", "intern and VP"]))
    assert reasons(out) == [R_X2]
    assert "remote and onsite" in out["clarifying_questions"][0].text


def test_ut_asm_13_hyderabad_resolves_to_india_without_pause(fake_llm):
    fake_llm.responses = [CLEAR]
    out = assess_request(st(role="Data Analyst", location="Hyderabad", country=None, country_resolution="unresolved"))
    assert out["is_ambiguous"] is False
    assert out["country"] == "in" and out["parent_region"] == "Telangana"
    assert out["assumptions_made"] == [
        "Hyderabad taken as Hyderabad, India; Hyderabad, Pakistan isn't covered by the job source"]


# ---- combinations, ranking, backstop --------------------------------------------------
def test_engineer_texas_fires_t1_and_l1(fake_llm):
    out = assess_request(st(role="Engineer", location="Texas", country="us"))
    assert reasons(out) == [R_L1, R_T1]
    ids = [q.id for q in out["clarifying_questions"]]
    assert ids == ["q1", "q2"]
    assert fake_llm.calls == []


def test_dominant_collision_resolves_with_assumption(fake_llm):
    fake_llm.responses = [CLEAR]
    out = assess_request(st(role="Data Analyst", location="London", country=None))
    assert out["is_ambiguous"] is False and out["country"] == "gb"
    assert "London taken as London, United Kingdom" in out["assumptions_made"][0]


def test_portland_same_country_candidates_still_asks(fake_llm):
    out = assess_request(st(role="Data Analyst", location="Portland", country=None))
    assert reasons(out) == [R_L2]
    fake_llm.responses = [CLEAR]
    out = assess_request(st(role="Data Analyst", location="Portland, Oregon", country=None))
    assert out["is_ambiguous"] is False and out["country"] == "us" and out["parent_region"] == "Oregon"


def test_questions_ranked_and_cut_to_three(fake_llm):
    out = assess_request(st(role="Engineer", location="Cambridge", country=None, multiple_roles=True,
                            contradictions=["remote and onsite"]))
    qs = out["clarifying_questions"]
    assert len(qs) == 3
    assert [q.reason_code for q in qs] == [R_X1, R_X2, R_L2]   # R-T1 is the lowest severity, cut
    assert [q.id for q in qs] == ["q1", "q2", "q3"]


def test_build_questions_dedup_and_llm_after_rules():
    f = [Finding(R_T1, "Which kind?", "as written"), Finding(R_T1, "dup", "x")]
    llm_qs = [ClarifyingQuestion(id="q1", text="Which kind?", reason_code="x", default_assumption="d"),
              ClarifyingQuestion(id="q2", text="Software or buildings?", reason_code="x", default_assumption="d")]
    qs = build_questions(f, llm_qs)
    assert [q.text for q in qs] == ["Which kind?", "Software or buildings?"]
    assert qs[1].reason_code == "LLM_BACKSTOP"


def test_backstop_flag_with_reason_asks(fake_llm):
    fake_llm.responses = [ClarificationCheck(
        needs_clarification=True, reason="Architect can mean software or buildings",
        questions=[ClarifyingQuestion(id="q1", text="Software or building architect?", reason_code="LLM",
                                      default_assumption="Search 'Architect' as written")])]
    out = assess_request(st(role="Cloud Architekt", location="Berlin", country="de"))
    assert out["is_ambiguous"] is True
    assert out["clarifying_questions"][0].reason_code == "LLM_BACKSTOP"


def test_backstop_flag_without_reason_ignored(fake_llm):
    fake_llm.responses = [ClarificationCheck(
        needs_clarification=True, reason="  ",
        questions=[ClarifyingQuestion(id="q1", text="?", reason_code="x", default_assumption="d")])]
    out = assess_request(st())
    assert out["is_ambiguous"] is False


def test_backstop_failure_rules_only_with_warning(fake_llm):
    fake_llm.responses = [RuntimeError("down"), RuntimeError("down")]
    out = assess_request(st())
    assert out["is_ambiguous"] is False
    assert [w.code for w in out["warnings"]] == ["ASSESS_LLM_FAILED"]


@pytest.mark.parametrize("role", ["Software Engineer", "Data Analyst", "Product Manager", "UX Designer"])
def test_specific_titles_are_not_umbrella(fake_llm, role):
    fake_llm.responses = [CLEAR]
    assert assess_request(st(role=role))["is_ambiguous"] is False

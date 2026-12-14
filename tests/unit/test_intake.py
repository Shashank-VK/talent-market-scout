"""UT-INT-01…08: the intake node (PRD §4.2 N1, §4.9, EC-34/41/46/47)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fakes import FROZEN_NOW

from scout.constants import API_CALL_BUDGET, MAX_REQUEST_CHARS
from scout.nodes.intake import intake, resolve_location, split_budget, validate_request
from scout.schemas import IntakeParse

CFG = {"configurable": {"thread_id": "t-123"}}
KEYS = ("role", "location", "country", "country_resolution", "parent_region", "seniority", "work_mode",
        "requested_currency", "budget_note", "user_request", "multiple_roles", "not_a_job", "contradictions")


def codes(out: dict, key: str = "warnings") -> list[str]:
    return [w.code for w in out.get(key, [])]


class _Item:
    def __init__(self, value):
        self.value = value


class FakeStore:
    def __init__(self, value):
        self._value = value
        self.calls = []

    def get(self, ns, key):
        self.calls.append((ns, key))
        return _Item(self._value) if self._value is not None else None


# ---- UT-INT-01 -------------------------------------------------------------------
def test_ut_int_01_fields_and_free_text_give_equal_state(fake_llm):
    parse = IntakeParse(role="Data Analyst", location="Bangalore", country="in", parent_region="Karnataka")
    fake_llm.responses = [parse, parse]
    a = intake({"user_request": "Data Analyst, Bangalore"}, CFG)
    b = intake({"role": "Data Analyst", "location": "Bangalore"}, CFG)
    assert {k: a.get(k) for k in KEYS} == {k: b.get(k) for k in KEYS}
    assert a["country"] == "in" and a["country_resolution"] == "alias"
    # contributor-tier rule: only the request text reaches the model, inside the data tag
    human = fake_llm.calls[0][-1].content
    assert "<user_request>" in human and "Data Analyst, Bangalore" in human


def test_ut_int_01b_writes_execution_fields(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    out = intake({"user_request": "Data Analyst, Bangalore"}, CFG)
    assert out["thread_id"] == "t-123"
    assert out["api_call_budget"] == API_CALL_BUDGET
    assert out["search_attempt"] == 1 and out["broaden_attempts"] == 0
    assert out["fetch_turns_this_pass"] == 0 and out["clarification_attempts"] == 0
    assert out["confidence_cap"] == "High" and out["execution_status"] == "running"
    assert isinstance(out["run_timestamp"], datetime) and out["run_timestamp"].tzinfo is not None
    assert out["models_used"] == ["fake-model"]
    # run_timestamp only if unset
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    out2 = intake({"user_request": "Data Analyst, Bangalore", "run_timestamp": FROZEN_NOW}, CFG)
    assert "run_timestamp" not in out2


# ---- UT-INT-02 -------------------------------------------------------------------
@pytest.mark.parametrize("loc,country,parent,region_only", [
    ("Bangalore", "in", "Karnataka", False),
    ("Bengaluru", "in", "Karnataka", False),
    ("Hubballi", "in", "Karnataka", False),
    ("Manchester", "gb", "North West England", False),
    ("Austin, TX", "us", "Texas", False),
    ("Zürich", "ch", None, False),
    ("Texas", "us", None, True),
    ("UK", "gb", None, True),
    ("Eindhoven", "nl", "North Brabant", False),
])
def test_ut_int_02_alias_map(loc, country, parent, region_only):
    info = resolve_location(loc)
    assert info.country == country
    assert info.parent_region == parent
    assert info.region_only is region_only


def test_ut_int_02b_alias_beats_llm_country(fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="gb")]
    out = intake({"user_request": "Engineer, Texas"}, CFG)
    assert out["country"] == "us" and out["country_resolution"] == "alias"


# ---- UT-INT-03 -------------------------------------------------------------------
def test_ut_int_03_budget_split(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    out = intake({"user_request": "Data Analyst 30 LPA, Bangalore"}, CFG)
    assert out["role"] == "Data Analyst"
    assert out["budget_note"] == "30 LPA"
    assert "30 LPA" not in fake_llm.calls[0][-1].content


@pytest.mark.parametrize("text,note", [
    ("Backend Engineer $140k, Austin", "$140k"),
    ("Data Scientist, London, budget £70,000 per year", "£70,000 per year"),
    ("Data Analyst, Pune", None),
    ("5 years experience Data Analyst, Pune", None),
])
def test_ut_int_03b_budget_regex(text, note):
    _, got = split_budget(text)
    assert got == note


def test_ut_int_03c_budget_in_explicit_role_field(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    out = intake({"role": "Data Analyst 30 LPA", "location": "Bangalore"}, CFG)
    assert out["role"] == "Data Analyst" and out["budget_note"] == "30 LPA"


# ---- UT-INT-04 (precedence, §4.9) ----------------------------------------------------
def test_ut_int_04_stored_currency_applied_when_not_stated(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    store = FakeStore({"preferred_currency": "USD"})
    out = intake({"user_request": "Data Analyst, Bangalore", "user_id": "u1"}, CFG, store=store)
    assert out["requested_currency"] == "USD"
    assert out["preferences_applied"] == {"requested_currency": "stored"}
    assert store.calls == [(("users", "u1", "preferences"), "scout")]


def test_ut_int_04b_explicit_beats_stored(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore", currency="GBP")]
    out = intake({"user_request": "Data Analyst, Bangalore in GBP"}, CFG, store=FakeStore({"preferred_currency": "USD"}))
    assert out["requested_currency"] == "GBP"
    assert out["preferences_applied"] == {}


def test_ut_int_04c_stored_country_for_remote_and_collision(fake_llm):
    fake_llm.responses = [IntakeParse(role="Backend Engineer", location=None, work_mode="remote"),
                          IntakeParse(role="Data Analyst", location="Cambridge")]
    store = FakeStore({"default_country": "us"})
    out = intake({"user_request": "Remote Backend Engineer"}, CFG, store=store)
    assert out["country"] == "us" and out["country_resolution"] == "stored_default"
    out = intake({"user_request": "Data Analyst, Cambridge"}, CFG, store=store)
    assert out["country"] == "us" and out["country_resolution"] == "stored_default"


def test_ut_int_04d_explicit_alias_beats_stored_country(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore")]
    out = intake({"user_request": "Data Analyst, Bangalore"}, CFG, store=FakeStore({"default_country": "us"}))
    assert out["country"] == "in" and out["country_resolution"] == "alias"


# ---- UT-INT-05 (parse failure) ---------------------------------------------------------
def test_ut_int_05_parse_failure_falls_back_to_comma_split(fake_llm):
    fake_llm.responses = [RuntimeError("down"), RuntimeError("down")]
    out = intake({"user_request": "Senior Data Analyst, Pune"}, CFG)
    assert out["role"] == "Senior Data Analyst" and out["location"] == "Pune"
    assert out["country"] == "in"
    assert "INTAKE_PARSE_FAILED" in codes(out)
    assert out["models_used"] == []


def test_ut_int_05b_no_comma_gives_whole_text_as_role(fake_llm):
    fake_llm.responses = [RuntimeError("down"), RuntimeError("down")]
    out = intake({"user_request": "Data Analyst"}, CFG)
    assert out["role"] == "Data Analyst" and out["location"] is None


# ---- UT-INT-06 (LLM country only if allowlisted) ------------------------------------------
def test_ut_int_06_unmapped_city_llm_country_allowlisted(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Engineer", location="Leeuwarden", country="nl")]
    out = intake({"user_request": "Data Engineer, Leeuwarden"}, CFG)
    assert out["country"] == "nl" and out["country_resolution"] == "llm_inferred"
    assert out["assumptions_made"] == ["Leeuwarden taken as Netherlands"]


def test_ut_int_06b_unsupported_city_stays_unresolved(fake_llm):
    fake_llm.responses = [IntakeParse(role="Recruiter", location="Dubai", country=None)]
    out = intake({"user_request": "Recruiter, Dubai"}, CFG)
    assert out["country"] is None and out["country_resolution"] == "unresolved"
    # a non-allowlisted code can't even be produced: the schema rejects it
    with pytest.raises(Exception):
        IntakeParse(role="Recruiter", location="Dubai", country="ae")


def test_ut_int_06c_llm_country_ignored_for_collision_city(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Cambridge", country="gb")]
    out = intake({"user_request": "Data Analyst, Cambridge"}, CFG)
    assert out["country"] is None  # assess_request asks UK or US (R-L2)


# ---- UT-INT-07 (empty / long input) -------------------------------------------------------
def test_ut_int_07_validate_request():
    with pytest.raises(ValueError):
        validate_request("   \n\t ")
    with pytest.raises(ValueError):
        validate_request("")
    assert len(validate_request("x" * 10_000)) == MAX_REQUEST_CHARS


def test_ut_int_07b_empty_request_in_node_fails_without_llm(fake_llm):
    out = intake({"user_request": "   "}, CFG)
    assert out["execution_status"] == "failed"
    assert codes(out, "errors") == ["EMPTY_REQUEST"]
    assert fake_llm.calls == []


def test_ut_int_07c_long_request_truncated(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Pune")]
    out = intake({"user_request": "Data Analyst, Pune " + "x" * 10_000}, CFG)
    assert "INPUT_TRUNCATED" in codes(out)
    assert len(out["user_request"]) <= MAX_REQUEST_CHARS


# ---- UT-INT-08 (invalid currency) ----------------------------------------------------------
def test_ut_int_08_invalid_currency_ignored(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Pune", currency="ZZZ")]
    out = intake({"user_request": "Data Analyst, Pune in ZZZ"}, CFG)
    assert out["requested_currency"] is None
    assert "INVALID_CURRENCY" in codes(out)


def test_ut_int_08b_explicit_field_currency_validated(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Pune")]
    out = intake({"role": "Data Analyst", "location": "Pune", "requested_currency": "usd"}, CFG)
    assert out["requested_currency"] == "USD" and "INVALID_CURRENCY" not in codes(out)


def test_remote_location_sets_work_mode(fake_llm):
    fake_llm.responses = [IntakeParse(role="Backend Engineer", location="Remote US")]
    out = intake({"user_request": "Backend Engineer, Remote US"}, CFG)
    assert out["work_mode"] == "remote" and out["country"] == "us"


def test_flags_copied_from_parse(fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Pune", multiple_roles=True,
                                      contradictions=["remote and onsite"])]
    out = intake({"user_request": "Data analyst or engineer, Pune, remote onsite"}, CFG)
    assert out["multiple_roles"] is True and out["contradictions"] == ["remote and onsite"]
    assert out["not_a_job"] is False
    assert datetime.now(timezone.utc) >= out["run_timestamp"]

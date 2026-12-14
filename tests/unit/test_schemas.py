"""UT-SCH-01…06: `MarketBrief` validators (PRD §4.8 A–E, §7.1)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from scout.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    SalaryBand,
    count_sentences,
)


def insight(**kw: Any) -> dict[str, Any]:
    base = dict(id="demand.volume", dimension="demand", statement="Demand is steady.", confidence="Medium",
                confidence_reason="Medium: 42 relevant postings from 9 direct employers", posting_count=42,
                metrics=[{"name": "Relevant postings", "value": 42, "unit": "postings"}],
                evidence_posting_ids=["a", "b"])
    base.update(kw)
    return base


def brief_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        generated_at=datetime(2026, 12, 15, 9, tzinfo=timezone.utc),
        request={"role": "Data Analyst", "location": "Bangalore", "country": "in"},
        search_scope={"requested_location": "Bangalore", "searched_location": "Bangalore", "widened": False,
                      "date_window_days": 60},
        summary="Demand is steady across many employers. Pay is rarely disclosed.",
        key_numbers=[{"name": "Relevant postings", "value": 42, "unit": "postings"}],
        insights=[insight()],
        recommendations={"suggested_job_title": "Data Analyst", "recommended_salary_band": None,
                         "salary_band_note": "Not enough usable salaries", "rationale": "Most common title."},
        hiring_outlook={"label": "Competitive", "reason": "Many direct employers are hiring."},
        run_notes={"thread_id": "t"},
        data_source={"name": "JSearch", "url": "https://example.test", "attribution_text": "Job data: JSearch"},
    )
    base.update(kw)
    return base


def test_valid_brief_builds():
    b = MarketBrief.model_validate(brief_dict())
    assert b.schema_version == "1.0" and b.run_notes.questions_and_answers == []


# ---- UT-SCH-01: summary 2-3 sentences ----------------------------------------------------------------
@pytest.mark.parametrize("summary", [
    "Only one sentence.",
    "One. Two. Three. Four.",
])
def test_summary_sentence_bounds_rejected(summary: str):
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(brief_dict(summary=summary))


@pytest.mark.parametrize("summary,n", [
    ("Node.js skills appear in many postings. Pay is rarely disclosed.", 2),
    ("Employers in the U.S. post most ads. Pay is 12.5% above last year. Hiring is steady.", 3),
    ("About 12.5% mention Python, e.g. for ETL. Most are mid level.", 2),
])
def test_summary_splitter_ignores_dots_in_names_numbers_abbrev(summary: str, n: int):
    assert count_sentences(summary) == n
    MarketBrief.model_validate(brief_dict(summary=summary))


def test_summary_length_cap():
    long = "A" * 400 + ". " + "B" * 400 + "."
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(brief_dict(summary=long))


# ---- UT-SCH-02: one-line reason --------------------------------------------------------------------
@pytest.mark.parametrize("reason", ["line one\nline two", "", "   ", "x" * 161])
def test_outlook_reason_one_line(reason: str):
    with pytest.raises(ValidationError):
        HiringOutlook(label="Competitive", reason=reason)


# ---- UT-SCH-03: label literal ----------------------------------------------------------------------
@pytest.mark.parametrize("label", ["Easy", "favourable", "Hard To Fill", ""])
def test_outlook_label_literal(label: str):
    with pytest.raises(ValidationError):
        HiringOutlook(label=label, reason="ok")


def test_outlook_labels_accepted():
    for label in ("Favourable", "Competitive", "Hard to fill"):
        assert HiringOutlook(label=label, reason="ok").label == label


# ---- UT-SCH-04: required fields ----------------------------------------------------------------------
@pytest.mark.parametrize("field", ["summary", "key_numbers", "insights", "recommendations", "hiring_outlook",
                                   "run_notes", "data_source", "search_scope", "request", "generated_at"])
def test_required_fields(field: str):
    d = brief_dict()
    d.pop(field)
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(d)


def test_recommendations_require_rationale_and_title():
    with pytest.raises(ValidationError):
        Recommendations(suggested_job_title="X", recommended_salary_band=None, salary_band_note="n")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Recommendations(recommended_salary_band=None, salary_band_note="n", rationale="r")  # type: ignore[call-arg]


# ---- UT-SCH-05: insight count, confidence, evidence ---------------------------------------------------
def test_insight_count_bounds():
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(brief_dict(insights=[]))
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(brief_dict(insights=[insight() for _ in range(13)]))
    MarketBrief.model_validate(brief_dict(insights=[insight() for _ in range(12)]))


def test_insight_confidence_required_and_literal():
    d = insight()
    d.pop("confidence")
    with pytest.raises(ValidationError):
        Insight.model_validate(d)
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(confidence="Very high"))


def test_insight_field_bounds():
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(evidence_posting_ids=[str(i) for i in range(11)]))
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(posting_count=-1))
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(statement="x" * 301))
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(confidence_reason="x" * 161))
    with pytest.raises(ValidationError):
        Insight.model_validate(insight(dimension="vibes"))


# ---- UT-SCH-06: a null band needs a note -----------------------------------------------------------
def test_null_band_needs_note():
    with pytest.raises(ValidationError):
        Recommendations(suggested_job_title="Data Analyst", recommended_salary_band=None, rationale="r")
    ok = Recommendations(suggested_job_title="Data Analyst", recommended_salary_band=None,
                         salary_band_note="Not enough usable salaries: 6 of 41 disclosed", rationale="r")
    assert ok.recommended_salary_band is None
    band = SalaryBand(currency="INR", p25=800000, median=1000000, p75=1200000, n_used=12)
    with_band = Recommendations(suggested_job_title="Data Analyst", recommended_salary_band=band, rationale="r")
    assert with_band.salary_band_note is None
    assert band.label.startswith("P25 market followers")

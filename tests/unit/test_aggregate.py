"""N11 `aggregate`: metric wiring, skeletons, caps, titles, failure isolation (PRD §4.2 N11, §4.6, §4.7)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from fakes import FROZEN_NOW, make_label, make_posting

from scout.constants import (
    MAX_EVIDENCE_IDS,
    OUTLOOK_CAVEAT,
    SUGGESTED_TITLE_MIN_COUNT,
    THIN_PREFIX,
)
from scout.nodes import aggregate as agg
from scout.nodes.aggregate import aggregate, clean_title, is_widened, suggested_title
from scout.schemas import BatchError, SearchPlan
from scout.tools import sources

IDS = ["demand.volume", "recency.age", "employers.top", "pay.band", "skills.top", "seniority.mix", "outlook"]


def make_state(n_rel: int = 30, n_adj: int = 4, n_irr: int = 2, companies: int = 12, *,
               titles: list[str] | None = None, pay: bool = True, **extra: Any) -> dict[str, Any]:
    """A post-screening state: n_rel relevant, n_adj adjacent ("Data Engineer"), n_irr irrelevant postings."""
    unique, labels = {}, {}
    for i in range(n_rel):
        title = titles[i % len(titles)] if titles else "Data Analyst"
        kw: dict[str, Any] = {}
        if pay and i % 2 == 0:
            kw["pay_text"] = f"Salary ₹{8 + i % 4},00,000 - ₹{10 + i % 4},00,000 per annum"
        p = make_posting(f"r{i:03d}", title=title, company=f"Employer {i % companies}",
                         created=FROZEN_NOW - timedelta(days=i % 20), **kw)
        unique[p.id] = p
        labels[p.id] = make_label(p.id, skills=["SQL", "Python", "Power BI"] if i % 3 else ["SQL", "Excel"],
                                  seniority="mid" if i % 2 else "junior",
                                  pay_period="year" if "pay_text" in kw else "unspecified")
    for i in range(n_adj):
        p = make_posting(f"a{i:03d}", title="Data Engineer", company=f"Adj {i}")
        unique[p.id] = p
        labels[p.id] = make_label(p.id, relevance="adjacent")
    for i in range(n_irr):
        p = make_posting(f"x{i:03d}", title="Sales Executive", company=f"Irr {i}")
        unique[p.id] = p
        labels[p.id] = make_label(p.id, relevance="irrelevant")
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", date_range=60, target_postings=60,
                      country="in")
    state: dict[str, Any] = dict(
        role="Data Analyst", location="Bangalore", country="in", seniority=None, thread_id="t-1",
        run_timestamp=FROZEN_NOW, unique_postings=unique, batch_results=labels, raw_postings=list(unique.values()),
        retrieved_postings=len(unique), market_totals=[], search_plan=plan, search_plans_used=[plan],
        broaden_attempts=0, confidence_cap="High", api_calls_used=3, warnings=[], errors=[], batch_errors=[],
    )
    state.update(extra)
    return state


def _sk(out: dict, sid: str):
    return next(s for s in out["analytics"].insight_skeletons if s.id == sid)


def test_relevant_set_skeletons_and_caveats():
    out = aggregate(make_state())
    a = out["analytics"]
    assert out["postings_analysed"] == 30 and a.demand.relevant == 30
    assert a.demand.unique == 36 and a.demand.screened == 36
    assert [s.id for s in a.insight_skeletons] == IDS
    for sk in a.insight_skeletons:
        assert len(sk.evidence_posting_ids) <= MAX_EVIDENCE_IDS
        assert all(pid.startswith("job-r") for pid in sk.evidence_posting_ids)   # evidence ⊆ R
        assert sk.template_statement and len(sk.confidence_reason) <= 160
    assert "one aggregator (JSearch) is used" in _sk(out, "demand.volume").caveat
    assert _sk(out, "outlook").caveat == OUTLOOK_CAVEAT
    assert "lower bounds" in _sk(out, "skills.top").caveat
    assert a.employers.distinct_direct_employers == 12
    assert _sk(out, "pay.band").posting_count == a.salary.n_used > 0
    assert any(m.unit == "currency_per_year" for m in _sk(out, "pay.band").metrics)
    assert "advertised range midpoint used as the point value" in out["assumptions_made"]
    assert a.outlook.label in ("Favourable", "Competitive", "Hard to fill")


def test_suggested_and_alternative_titles():
    out = aggregate(make_state())
    a = out["analytics"]
    assert a.suggested_title == "Data Analyst" and a.suggested_title_count == 30
    assert [(t.title, t.posting_count) for t in a.alternative_titles] == [("Data Engineer", 4)]


def test_title_mode_ties_shortest_then_alpha_and_cleaning():
    ps = [make_posting(i, title=t) for i, t in enumerate(
        ["BI Analyst", "BI Analyst", "BI Analyst", "Data Analyst", "Data Analyst", "Data Analyst",
         "Data Analyst (m/f/d)"])]
    assert suggested_title(ps, "Analyst")[:2] == ("Data Analyst", 4)
    ps = [make_posting(i, title=t) for i, t in enumerate(["Zeta Analyst"] * 3 + ["Beta Analyst"] * 3)]
    assert suggested_title(ps, "Analyst")[0] == "Beta Analyst"
    assert clean_title("Urgent Hiring Data Analyst (Remote) - REQ-12345") == "Data Analyst"


def test_varied_titles_fall_back_to_requested_role_with_assumption():
    titles = [f"Analyst Type {chr(65 + i)}" for i in range(10)]
    out = aggregate(make_state(n_rel=10, titles=titles))
    a = out["analytics"]
    assert a.suggested_title == "Data Analyst"
    assert any("requested role" in x for x in out["assumptions_made"])
    assert SUGGESTED_TITLE_MIN_COUNT == 3


def test_zero_relevant_postings():
    out = aggregate(make_state(n_rel=0))
    a = out["analytics"]
    assert out["postings_analysed"] == 0
    assert all(sk.confidence == "Low" for sk in a.insight_skeletons)
    assert a.outlook.label == "Hard to fill" and a.outlook.row == 0
    assert _sk(out, "outlook").template_statement.startswith(THIN_PREFIX.format(n=0))
    assert _sk(out, "demand.volume").metrics == []          # never a 0 posing as a measurement
    assert a.suggested_title == "Data Analyst"
    assert any(w.code == "NO_RELEVANT_POSTINGS" for w in out["warnings"])


def test_metric_failure_is_isolated(monkeypatch: pytest.MonkeyPatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bad data")

    monkeypatch.setattr(agg, "compute_salary", boom)
    out = aggregate(make_state())
    a = out["analytics"]
    assert a.salary.insufficient and a.salary.currency == "INR"
    assert [w.code for w in out["warnings"]] == ["METRIC_FAILED"]
    assert a.recency.n_dated == 30 and not a.skills.insufficient      # the others still computed
    assert _sk(out, "pay.band").confidence == "Low"


def test_caps_confidence_cap_skipped_batches_and_thin_data():
    big = make_state(n_rel=70, companies=20)
    assert _sk(aggregate(big), "demand.volume").confidence == "High"
    capped = aggregate(make_state(n_rel=70, companies=20, confidence_cap="Medium"))
    assert all(sk.confidence != "High" for sk in capped["analytics"].insight_skeletons)
    failed = [BatchError(batch_id="p1-b05", posting_ids=[f"lost{i}" for i in range(20)], reason="x")]
    skipped = aggregate(make_state(n_rel=70, companies=20, batch_errors=failed))
    dv = _sk(skipped, "demand.volume")
    assert dv.confidence == "Medium" and "skipped batches" in dv.confidence_reason
    thin = aggregate(make_state(n_rel=6, companies=6))
    assert all(sk.confidence == "Low" for sk in thin["analytics"].insight_skeletons)


def test_widened_and_fetch_stopped_reach_the_outlook():
    plan = SearchPlan(title_variants=["Data Analyst"], location="Karnataka", date_range=90, target_postings=60,
                      country="in", broaden_level=2, widened_from="Hubballi")
    st = make_state(n_rel=30, location="Hubballi", search_plan=plan, broaden_attempts=2)
    assert is_widened(st)
    out = aggregate(st)
    assert out["analytics"].outlook.confidence != "High"
    stopped = aggregate(make_state(n_rel=30, fatal_fetch_error="RATE_LIMITED", broaden_attempts=1))
    assert stopped["analytics"].outlook.fetch_stopped and stopped["analytics"].outlook.confidence == "Low"
    not_stopped = aggregate(make_state(n_rel=30, fatal_fetch_error="RATE_LIMITED", broaden_attempts=2))
    assert not not_stopped["analytics"].outlook.fetch_stopped


def test_snippet_only_source_caps_skills_and_names_source():
    class Adzunaish:
        name = "adzuna"
        snippets_only = True

    sources.set_job_source(Adzunaish())  # type: ignore[arg-type]
    out = aggregate(make_state(n_rel=80, companies=20))
    sk = _sk(out, "skills.top")
    assert sk.confidence != "High" and sk.caveat.startswith("Skill counts are lower bounds (snippets only)")
    assert "(Adzuna)" in _sk(out, "demand.volume").caveat
    assert out["analytics"].snippets_only


def test_seniority_fallback_caps_skills_and_adds_note():
    out = aggregate(make_state(n_rel=40, companies=15, seniority="senior"))
    sk = _sk(out, "skills.top")
    assert sk.confidence != "High"
    assert "skills from all levels" in sk.caveat
    assert any("from all levels" in x for x in out["assumptions_made"])

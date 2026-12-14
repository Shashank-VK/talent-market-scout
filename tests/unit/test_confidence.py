"""UT-CONF-01…07: confidence thresholds and caps (PRD §4.7)."""

from __future__ import annotations

from scout.analysis.confidence import (
    apply_caps,
    compensation_confidence,
    demand_confidence,
    employers_confidence,
    lower,
    recency_confidence,
    skills_caveat,
    skills_confidence,
)
from scout.schemas import SalaryStats


def test_conf_01_demand_boundaries():
    assert demand_confidence(60, 15, 30.0)[0] == "High"
    assert demand_confidence(59, 15, 30.0)[0] == "Medium"
    assert demand_confidence(60, 14, 30.0)[0] == "Medium"
    assert demand_confidence(60, 15, 30.1)[0] == "Medium"
    assert demand_confidence(25, 5, 80.0)[0] == "Medium"
    assert demand_confidence(24, 5, 10.0)[0] == "Low"
    assert demand_confidence(100, 0, 0.0)[0] == "Low"
    lvl, reason = demand_confidence(60, 15, 20.0)
    assert reason.startswith("High: ") and len(reason) <= 160


def test_conf_02_recency_and_employers():
    assert recency_confidence(60, 6)[0] == "High"       # 6/66 = 9.1% unknown
    assert recency_confidence(60, 7)[0] == "Medium"     # 10.4%
    assert recency_confidence(25, 50)[0] == "Medium"
    assert recency_confidence(24, 0)[0] == "Low"
    assert employers_confidence(60, 15, 20.0)[0] == "High"
    assert employers_confidence(60, 15, 20.5)[0] == "Medium"
    assert employers_confidence(25, 5, 0)[0] == "Medium"
    assert employers_confidence(25, 4, 0)[0] == "Low"
    assert employers_confidence(80, 0, 0)[0] == "Low"


def _sal(**kw) -> SalaryStats:
    base = dict(currency="INR", n_used=30, distinct_employers_used=5, max_employer_share_used=50.0,
                disclosure_pct=25.0, insufficient=False)
    base.update(kw)
    return SalaryStats(**base)


def test_conf_03_compensation_boundaries():
    lvl, reason = compensation_confidence(_sal())
    assert lvl == "High"
    assert compensation_confidence(_sal(max_employer_share_used=50.1))[0] == "Medium"
    assert compensation_confidence(_sal(disclosure_pct=24.9))[0] == "Medium"
    assert compensation_confidence(_sal(n_used=29))[0] == "Medium"
    assert compensation_confidence(_sal(n_used=10, distinct_employers_used=3))[0] == "Medium"
    assert compensation_confidence(_sal(n_used=9, distinct_employers_used=3))[0] == "Low"
    lvl, reason = compensation_confidence(_sal(n_used=42, distinct_employers_used=9, max_employer_share_used=60))
    assert reason == "Medium: 42 disclosed salaries from 9 employers"
    assert "not enough data" in compensation_confidence(_sal(n_used=4))[1]


def test_conf_04_skills_snippets_only_never_high():
    assert skills_confidence(200, 50, snippets_only=True)[0] == "Medium"
    assert skills_confidence(60, 15, snippets_only=False)[0] == "High"
    assert skills_confidence(59, 15, snippets_only=False)[0] == "Medium"
    assert skills_confidence(25, 5, snippets_only=False)[0] == "Medium"
    assert skills_confidence(25, 4, snippets_only=False)[0] == "Low"
    assert "1,500 characters" in skills_caveat(False)
    assert "snippets" in skills_caveat(True)


def test_conf_05_caps_lower_only():
    lvl, reason = apply_caps("Low", "Low: 3 things", n_relevant=100, confidence_cap="Medium",
                             seniority_fallback=True)
    assert (lvl, reason) == ("Low", "Low: 3 things")
    lvl, reason = apply_caps("High", "High: 80 postings", n_relevant=80, confidence_cap="Medium")
    assert lvl == "Medium" and reason.startswith("Medium: 80 postings") and len(reason) <= 160
    assert apply_caps("High", "High: x", n_relevant=80)[0] == "High"
    assert apply_caps("High", "High: x", n_relevant=80, seniority_fallback=True)[0] == "Medium"
    assert apply_caps("High", "High: x", n_relevant=80, skipped_batch_share=20.0)[0] == "High"
    assert apply_caps("High", "High: x", n_relevant=80, skipped_batch_share=20.1)[0] == "Medium"
    assert lower("High", "Low") == "Low" and lower("Medium", "High") == "Medium"


def test_conf_06_thin_data_low_everywhere():
    for lvl in ("High", "Medium", "Low"):
        assert apply_caps(lvl, f"{lvl}: x", n_relevant=9)[0] == "Low"
    assert apply_caps("High", "High: x", n_relevant=10)[0] == "High"


def test_conf_07_pay_disclosure_cap():
    assert apply_caps("High", "High: x", n_relevant=80, disclosure_pct=24.9)[0] == "Medium"
    assert apply_caps("High", "High: x", n_relevant=80, disclosure_pct=25.0)[0] == "High"
    long = "High: " + "x" * 200
    assert len(apply_caps("High", long, n_relevant=80, disclosure_pct=1.0)[1]) <= 160

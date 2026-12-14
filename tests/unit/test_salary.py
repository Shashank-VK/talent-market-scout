"""UT-SAL-01..12 and pay_text parsing (PRD §4.6B; JSearch probe research/26)."""

from __future__ import annotations

import pytest
from fakes import make_label, make_posting

from scout.analysis.salary import compute_salary, parse_pay_text


def _run(specs, country="us", labels=None, **kw):
    """specs: list of dicts of Posting fields; each gets a distinct id and company."""
    posts = [make_posting(i, **s) for i, s in enumerate(specs)]
    return compute_salary(posts, labels or {}, country, **kw), posts


# ---- pay_text parsing ----------------------------------------------------------
@pytest.mark.parametrize("text,country,expected", [
    ("$163,500 – $190,500 annually", "us", (163500, 190500, "USD", "year")),
    ("Salary: $110,000–$120,000", "us", (110000, 120000, "USD", None)),
    ("₹6,00,000 - ₹9,00,000 per annum", "in", (600000, 900000, "INR", "year")),
    ("6-9 LPA", "in", (600000, 900000, "INR", "year")),
    ("12 lakh", "in", (1200000, 1200000, "INR", None)),
    ("₹1,20,000 LPA", "in", (120000, 120000, "INR", "year")),
    ("£45k-£55k", "gb", (45000, 55000, "GBP", None)),
    ("$50/hr", "us", (50, 50, "USD", "hour")),
    ("$35 - $45 an hour", "us", (35, 45, "USD", "hour")),
    ("€60.000", "de", (60000, 60000, "EUR", None)),
    ("Rs. 50,000 per month", "in", (50000, 50000, "INR", "month")),
    ("3-5 years experience; salary $90,000", "in", (90000, 90000, "USD", None)),
    ("Pay: 110,000 - 120,000 per year", "us", (110000, 120000, None, "year")),
    ("Hourly rate: $35", "us", (35, 35, "USD", "hour")),
    ("S$6,000 per month", "sg", (6000, 6000, "SGD", "month")),
    ("$5,000/yr", "sg", (5000, 5000, "SGD", "year")),
])
def test_parse_pay_text(text, country, expected):
    pp = parse_pay_text(text, country)
    assert pp is not None
    assert (pp.min, pp.max, pp.currency, pp.period) == expected


@pytest.mark.parametrize("text", [None, "", "No salary info", "401(k) match and 5 years experience",
                                  "Founded in 2015 with 40 hours a week"])
def test_parse_pay_text_none(text):
    assert parse_pay_text(text, "us") is None


# ---- UT-SAL-01 parse / INVALID --------------------------------------------------
def test_ut_sal_01_parse_and_invalid():
    s, _ = _run([{"pay_text": "₹12,00,000 per annum"}, {"pay_text": "₹9,00,000/yr"}], country="in")
    assert s.exclusions["INVALID"] == 0 and s.n_disclosed == 2
    s, _ = _run([{"salary_min": 0.0, "salary_max": 0.0}, {"salary_min": float("nan")},
                 {"salary_min": -5.0}, {"pay_text": "$0 per year"}])
    assert s.exclusions["INVALID"] == 4
    assert s.n_used == 0


# ---- UT-SAL-02 annualisation -----------------------------------------------------
@pytest.mark.parametrize("value,tag,annual", [
    (40.0, "hour", 83200), (400.0, "day", 104000), (1000.0, "week", 52000), (5000.0, "month", 60000),
])
def test_ut_sal_02_annualise(value, tag, annual):
    posts = [make_posting(i, salary_min=value) for i in range(5)]
    labels = {p.id: make_label(f"P{i}", pay_period=tag) for i, p in enumerate(posts)}
    s = compute_salary(posts, labels, "us")
    assert s.median == annual and s.n_used == 5


def test_hourly_assumption_and_source_period_first():
    s, _ = _run([{"salary_min": 50.0, "salary_period": "hour"}] * 5)
    assert s.median == 104000
    assert "hourly pay annualised at 2,080 h" in s.assumptions


# ---- UT-SAL-03/10/11 period order ------------------------------------------------
def test_ut_sal_03_annual_band_beats_tag():
    posts = [make_posting(1, salary_min=60000.0)]
    s = compute_salary(posts, {"job-1": make_label(pay_period="month")}, "us")
    assert s.period_conflicts == 1
    s5 = compute_salary([make_posting(i, salary_min=60000.0) for i in range(5)],
                        {f"job-{i}": make_label(pay_period="month") for i in range(5)}, "us")
    assert s5.median == 60000 and s5.period_conflicts == 5


def test_ut_sal_10_marker_beats_band():
    s, _ = _run([{"pay_text": "$260 per hour"}] * 5)
    assert s.median == 540800
    s, _ = _run([{"pay_text": "₹1,20,000 LPA"}] * 5, country="in")
    assert s.median == 120000 and s.period_conflicts == 5   # band says month; marker wins
    s, _ = _run([{"pay_text": "£31,200 a year (about £15 an hour)"}] * 5, country="gb")
    assert s.median == 31200


def test_ut_sal_11_marker_out_of_bounds_falls_through_and_gap_ambiguous():
    posts = [make_posting(i, salary_min=260.0) for i in range(5)]
    labels = {p.id: make_label(pay_period="month") for p in posts}   # 3,120/yr is out of bounds
    s = compute_salary(posts, labels, "us")
    assert s.median == 67600                                          # day band: 260 x 260
    s, _ = _run([{"pay_text": "Pay: $200"}])
    assert s.exclusions["AMBIGUOUS_PERIOD"] == 1
    s, _ = _run([{"pay_text": "R$ 8.000"}], country="br")             # no bands, no tag
    assert s.exclusions["AMBIGUOUS_PERIOD"] == 1


# ---- UT-SAL-12 foreign currency -----------------------------------------------
def test_ut_sal_12_foreign_currency():
    s, _ = _run([{"pay_text": "$90,000 per year"}], country="in")
    assert s.exclusions["FOREIGN_CURRENCY"] == 1
    s, _ = _run([{"pay_text": "£60,000 per year"}], country="us")
    assert s.exclusions["FOREIGN_CURRENCY"] == 1
    for c in ("us", "sg", "au"):
        s, _ = _run([{"pay_text": "$90,000 per year"}], country=c)
        assert s.exclusions["FOREIGN_CURRENCY"] == 0 and s.currency != "INR"


# ---- UT-SAL-08 currency note ---------------------------------------------------
def test_ut_sal_08_currency_note_no_conversion():
    s, _ = _run([{"salary_min": 100000.0}] * 5, requested_currency="EUR")
    assert s.currency == "USD" and s.median == 100000
    assert "EUR" in s.currency_note and "not converted" in s.currency_note
    s, _ = _run([{"salary_min": 100000.0}] * 5, requested_currency="usd")
    assert s.currency_note is None


# ---- UT-SAL-04 quartiles -------------------------------------------------------
def test_ut_sal_04_quartiles_inclusive():
    vals = [40000.0, 45000.0, 52000.0, 61000.0, 70000.0, 100000.0]
    s, _ = _run([{"salary_min": v} for v in vals])
    assert (s.p25, s.median, s.p75, s.iqr, s.min, s.max) == (46750, 56500, 67750, 21000, 40000, 100000)
    s, _ = _run([{"salary_min": v} for v in (50000.0, 60000.0, 70000.0, 80000.0, 90000.0)])
    assert (s.p25, s.median, s.p75) == (60000, 70000, 80000)


def test_midpoint_and_swap():
    s, _ = _run([{"salary_min": 120000.0, "salary_max": 100000.0}] * 5)
    assert s.median == 110000
    assert any("swapped" in a for a in s.assumptions)
    assert any("midpoint" in a for a in s.assumptions)


# ---- UT-SAL-05/06/07 disclosure / insufficient ----------------------------------
def test_ut_sal_05_zero_disclosure():
    s, _ = _run([{}] * 6)
    assert s.disclosure_pct == 0.0 and s.insufficient and s.median is None
    assert s.exclusions["MISSING"] == 6


def test_ut_sal_06_predicted_only_excluded():
    s, _ = _run([{"salary_min": 90000.0, "salary_is_predicted": True}] * 5)
    assert s.exclusions["PREDICTED"] == 5 and s.n_disclosed == 0 and s.insufficient


def test_ut_sal_07_n4_vs_n5_and_disclosure_counts_pay_text():
    s4, _ = _run([{"pay_text": "$100,000 a year"}] * 4 + [{}] * 4)
    assert s4.insufficient and s4.median is None and s4.n_used == 4
    assert s4.disclosure_pct == 50.0 and s4.n_disclosed == 4
    s5, _ = _run([{"pay_text": "$100,000 a year"}] * 5)
    assert not s5.insufficient and s5.median == 100000


# ---- UT-SAL-09 outliers / bounds ------------------------------------------------
def test_ut_sal_09_outlier_fence_only_n10():
    base = [{"salary_min": 50000.0 + 1000 * i} for i in range(9)]
    s10, _ = _run(base + [{"salary_min": 900000.0}])
    assert s10.exclusions["OUTLIER"] == 1 and s10.n_used == 9
    s9, _ = _run(base[:8] + [{"salary_min": 900000.0}])
    assert s9.exclusions["OUTLIER"] == 0 and s9.n_used == 9


def test_ut_sal_09_bounds_per_currency():
    assert _run([{"salary_min": 1100000.0}])[0].exclusions["OUT_OF_BOUNDS"] == 1
    assert _run([{"salary_min": 800000.0}], country="gb")[0].exclusions["OUT_OF_BOUNDS"] == 1
    assert _run([{"salary_min": 800000.0}], country="au")[0].exclusions["OUT_OF_BOUNDS"] == 0
    assert _run([{"pay_text": "₹3,00,00,000 per annum"}], country="in")[0].exclusions["OUT_OF_BOUNDS"] == 1
    posts = [make_posting(1, salary_min=5_000_000.0)]
    s = compute_salary(posts, {"job-1": make_label(pay_period="year")}, "br")
    assert s.exclusions["OUT_OF_BOUNDS"] == 0 and s.n_used == 1    # no absolute bound for BRL


# ---- step 10 seniority scope, employer stats, evidence ---------------------------
def test_seniority_scope_and_fallback():
    posts = [make_posting(i, salary_min=100000.0 + 1000 * i) for i in range(12)]
    labels = {p.id: make_label(seniority="senior" if i < 5 else "mid") for i, p in enumerate(posts)}
    s = compute_salary(posts, labels, "us", seniority="senior")
    assert s.n_used == 5 and not s.seniority_fallback
    labels[posts[0].id] = make_label(seniority="mid")
    s = compute_salary(posts, labels, "us", seniority="senior")
    assert s.n_used == 12 and s.seniority_fallback
    assert s.seniority_note == "pay from all levels (n at the requested level = 4)"


def test_employer_concentration_and_evidence():
    posts = [make_posting(i, salary_min=100000.0, company="Acme" if i < 8 else f"Co {i}") for i in range(12)]
    s = compute_salary(posts, {}, "us")
    assert s.distinct_employers_used == 5
    assert s.max_employer_share_used == round(100 * 8 / 12, 1)
    assert len(s.evidence_ids) == 10 and s.evidence_ids[0] == "job-0"

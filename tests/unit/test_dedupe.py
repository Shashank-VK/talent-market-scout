"""UT-DED-01..09: deduplication (PRD §4.6A)."""

from __future__ import annotations

from datetime import timedelta

from fakes import FROZEN_NOW, make_posting

from scout.analysis.dedupe import dedupe, norm_company, norm_text, norm_title
from scout.schemas import salary_signature


def test_norm_helpers():
    assert norm_text("  C++ / C#   Developer!! ") == "c++ c# developer"
    assert norm_company("Acme Technologies Pvt. Ltd.") == "acme technologies"
    assert norm_company("Globex Corporation") == "globex"
    assert norm_company("Co") == "co"  # never empties a name
    assert norm_title("Data Analyst (m/f/d) - URGENT REQ-12345") == "data analyst"
    assert norm_title("Senior Data Analyst | Immediate Joiner [Remote]") == "senior data analyst"
    assert norm_title("Data Analyst #4521") == "data analyst"


def test_ut_ded_01_same_id():
    r = dedupe([make_posting(1), make_posting(1, fetched_pass=2)])
    assert list(r.unique) == ["job-1"]
    assert r.duplicates_removed == 1


def test_ut_ded_02_same_key_different_ids():
    a = make_posting(1)
    b = make_posting(2, company="Company 1 Pvt Ltd", title="Data Analyst (m/f/d)")
    r = dedupe([a, b])
    assert list(r.unique) == ["job-1"]
    assert r.duplicates_removed == 1


def test_ut_ded_03_missing_id_dropped():
    r = dedupe([make_posting(1, id=""), make_posting(2), make_posting(3, id="   ")])
    assert list(r.unique) == ["job-2"]
    assert r.missing_id_removed == 2


def test_ut_ded_04_missing_company_uses_snippet_hash():
    a = make_posting(1, company=None, snippet="Bank needs an analyst for risk reports")
    b = make_posting(2, company=None, snippet="Retailer needs an analyst for sales dashboards")
    c = make_posting(3, company="Confidential", snippet="Bank needs an analyst for risk reports")
    r = dedupe([a, b, c])
    assert set(r.unique) == {"job-1", "job-2"}  # c = same undisclosed ad as a
    assert r.duplicates_removed == 1


def test_ut_ded_05_first_seen_kept_and_filled():
    first = make_posting(1, created=None, pay_text=None)
    later = make_posting(2, company="Company 1", created=FROZEN_NOW - timedelta(days=3),
                         pay_text="Salary: ₹6,00,000 - ₹9,00,000 per annum", snippet="later copy text")
    r = dedupe([first, later])
    kept = r.unique["job-1"]
    assert list(r.unique) == ["job-1"]
    assert kept.pay_text == "Salary: ₹6,00,000 - ₹9,00,000 per annum"
    assert kept.salary_snippet == later.pay_text
    assert kept.created == later.created
    assert first.pay_text is None  # input not mutated

    # structured salary donated; a predicted salary on the kept copy counts as missing
    k2 = make_posting(5, salary_min=50000.0, salary_max=60000.0, salary_is_predicted=True)
    d2 = make_posting(6, company="Company 5", salary_min=70000.0, salary_max=80000.0, snippet="per annum")
    kept2 = dedupe([k2, d2]).unique["job-5"]
    assert (kept2.salary_min, kept2.salary_max, kept2.salary_is_predicted) == (70000.0, 80000.0, False)
    assert kept2.salary_snippet == "per annum"

    # a kept salary is never overwritten
    k3 = make_posting(7, pay_text="$100,000 a year")
    d3 = make_posting(8, company="Company 7", pay_text="$200,000 a year")
    assert dedupe([k3, d3]).unique["job-7"].pay_text == "$100,000 a year"


def test_ut_ded_06_no_cap_third_pass_kept():
    raw = [make_posting(i, fetched_pass=1 + (i >= 150)) for i in range(300)]
    raw += [make_posting(1000 + i, fetched_pass=3) for i in range(30)]
    r = dedupe(raw)
    assert len(r.unique) == 330
    assert all(f"job-{1000 + i}" in r.unique for i in range(30))


def test_ut_ded_07_idempotent():
    raw = [make_posting(1), make_posting(1), make_posting(2, company="Company 1"), make_posting(3),
           make_posting(4, id="")]
    r1, r2 = dedupe(raw), dedupe(raw)
    assert r1 == r2
    r3 = dedupe(list(r1.unique.values()))
    assert r3.unique == r1.unique
    assert (r3.duplicates_removed, r3.missing_id_removed, r3.multi_location_merged) == (0, 0, 0)


def test_ut_ded_08_same_ad_in_five_cities():
    cities = ["Bengaluru", "Mumbai", "Pune", "Chennai", "Hyderabad"]
    raw = [make_posting(i, company="Acme", snippet="Remote data analyst role, SQL and Python.",
                        location_area=["IN", "", c], location_display=c) for i, c in enumerate(cities)]
    r = dedupe(raw)
    assert list(r.unique) == ["job-0"]
    assert r.multi_location_merged == 4
    assert r.duplicates_removed == 0


def test_ut_ded_09_filled_salary_changes_signature():
    first = make_posting(1)
    later = make_posting(2, company="Company 1", pay_text="$90,000 - $110,000 a year")
    before = salary_signature(first)
    after = salary_signature(dedupe([first, later]).unique["job-1"])
    assert before != after

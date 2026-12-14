"""UT-EMP-01..04: top hiring employers (PRD §4.6D metric 3)."""

from __future__ import annotations

from fakes import make_label, make_posting

from scout.analysis.employers import compute_employers, is_known_agency


def _posts(companies):
    return [make_posting(i, company=c) for i, c in enumerate(companies)]


def test_ut_emp_01_unique_posting_counts_and_display_name():
    posts = _posts(["Acme Pvt Ltd", "Acme", "ACME", "acme", "Globex", "Initech"])
    e = compute_employers(posts, {})
    assert e.top_direct[0].count == 4
    assert e.top_direct[0].name == "ACME"   # tie between spellings (1 each) -> alphabetical
    assert e.top_direct[0].share == round(100 * 4 / 6, 1)
    assert e.distinct_direct_employers == 3
    assert e.top1_share == round(100 * 4 / 6, 1)
    posts2 = _posts(["Acme Ltd", "Acme Ltd", "Acme"])
    assert compute_employers(posts2, {}).top_direct[0].name == "Acme Ltd"   # most frequent spelling


def test_ut_emp_02_tie_name_asc_and_top5():
    posts = _posts(["zeta", "Alpha", "beta", "Gamma", "delta", "Epsilon", "Alpha"])
    e = compute_employers(posts, {})
    assert [c.name for c in e.top_direct] == ["Alpha", "beta", "delta", "Epsilon", "Gamma"]
    assert len(e.top_direct) == 5 and e.distinct_direct_employers == 6


def test_ut_emp_03_undisclosed_excluded():
    posts = _posts([None, "Confidential", "", "Acme"])
    e = compute_employers(posts, {})
    assert [c.name for c in e.top_direct] == ["Acme"]
    assert e.undisclosed_share == 75.0
    assert e.top_direct[0].share == 25.0


def test_ut_emp_04_agency_rule_and_all_agency():
    posts = _posts(["Staffy", "Staffy", "Staffy", "Staffy", "Directco", "Directco", "Directco",
                    "Randstad India Pvt Ltd", "Reed Elsevier"])
    labels = {"job-0": make_label(is_agency=True), "job-1": make_label(is_agency=True),  # 2/4 = 50% -> agency
              "job-4": make_label(is_agency=True)}                                          # 1/3 -> direct
    e = compute_employers(posts, labels)
    assert [c.name for c in e.top_direct] == ["Directco", "Reed Elsevier"]
    assert e.agency_names == ["Staffy", "Randstad India Pvt Ltd"]
    assert e.agency_share == round(100 * 5 / 9, 1)
    assert not e.insufficient

    all_agency = compute_employers(_posts(["Hays", "Robert Half", "TEKsystems Inc"]), {})
    assert all_agency.top_direct == [] and all_agency.distinct_direct_employers == 0
    assert all_agency.insufficient and all_agency.agency_share == 100.0 and all_agency.top1_share == 0.0


def test_known_agency_matching():
    assert is_known_agency("Kelly Services")
    assert is_known_agency("TeamLease Services Limited")
    assert is_known_agency("Quess Corp Ltd")
    assert not is_known_agency("Reed Elsevier")
    assert not is_known_agency("Acme")


def test_empty_relevant():
    e = compute_employers([], {})
    assert e.insufficient and e.top_direct == [] and e.agency_share == 0.0

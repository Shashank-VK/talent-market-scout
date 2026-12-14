"""UT-SEN-01/02: seniority distribution and scoping fallbacks (PRD §4.6D, R11)."""

from __future__ import annotations

from fakes import make_label, make_posting

from scout.analysis.seniority import compute_seniority, fallback_note, scope_by_seniority
from scout.constants import SENIORITY_MIN_N, SENIORITY_MIN_N_PAY


def _setup(n_senior, n_other=10):
    posts = [make_posting(i) for i in range(n_senior + n_other)]
    labels = {p.id: make_label(seniority="senior" if i < n_senior else "mid") for i, p in enumerate(posts)}
    return posts, labels


def test_distribution_all_levels_present():
    posts, labels = _setup(3, 2)
    posts.append(make_posting(99))  # unlabelled -> unspecified
    s = compute_seniority(posts, labels, "senior")
    assert s.distribution == {"intern": 0, "junior": 0, "mid": 2, "senior": 3, "lead": 0, "unspecified": 1}
    assert s.requested == "senior" and s.n_at_requested == 3
    assert compute_seniority(posts, labels, None).n_at_requested == 0


def test_ut_sen_01_demand_skills_fallback_below_10():
    posts, labels = _setup(9)
    scope, fb = scope_by_seniority(posts, labels, "senior", SENIORITY_MIN_N)
    assert fb and len(scope) == 19
    assert fallback_note("skills", 9) == "skills from all levels (n at the requested level = 9)"
    posts, labels = _setup(10)
    scope, fb = scope_by_seniority(posts, labels, "senior", SENIORITY_MIN_N)
    assert not fb and len(scope) == 10


def test_ut_sen_02_pay_fallback_below_5():
    posts, labels = _setup(4)
    scope, fb = scope_by_seniority(posts, labels, "senior", SENIORITY_MIN_N_PAY)
    assert fb and len(scope) == 14
    assert fallback_note("pay", 4) == "pay from all levels (n at the requested level = 4)"
    posts, labels = _setup(5)
    scope, fb = scope_by_seniority(posts, labels, "senior", SENIORITY_MIN_N_PAY)
    assert not fb and len(scope) == 5


def test_no_requested_level():
    posts, labels = _setup(2)
    scope, fb = scope_by_seniority(posts, labels, None, SENIORITY_MIN_N)
    assert not fb and len(scope) == 12

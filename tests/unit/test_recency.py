"""UT-REC-01..04: recency and age distribution, plus the stale share (PRD §4.6D, §4.7)."""

from __future__ import annotations

from datetime import timedelta

from fakes import FROZEN_NOW, make_posting

from scout.analysis.recency import age_days, compute_recency


def _aged(i, days, hours=0):
    return make_posting(i, created=FROZEN_NOW - timedelta(days=days, hours=hours))


def test_ut_rec_01_age_floor():
    assert age_days(FROZEN_NOW - timedelta(days=7, hours=23), FROZEN_NOW) == 7
    assert age_days(FROZEN_NOW - timedelta(hours=23), FROZEN_NOW) == 0
    assert age_days(FROZEN_NOW.replace(tzinfo=None) - timedelta(days=2), FROZEN_NOW) == 2  # naive = UTC


def test_ut_rec_02_bucket_edges():
    ages = [7, 8, 14, 15, 30, 31, 60, 61, 90]
    r = compute_recency([_aged(i, a) for i, a in enumerate(ages)], FROZEN_NOW)
    assert r.buckets == {"0-7": 1, "8-14": 2, "15-30": 2, "31-60": 2, "61-90": 2}
    assert r.bucket_pct["0-7"] == round(100 / 9, 1)
    assert r.median_age_days == 30.0
    assert r.share_within_7d == round(100 / 9, 1)
    assert r.n_dated == 9 and not r.insufficient


def test_ut_rec_03_future_dates():
    posts = [make_posting(1, created=FROZEN_NOW + timedelta(hours=12)),
             make_posting(2, created=FROZEN_NOW + timedelta(days=2))]
    r = compute_recency(posts, FROZEN_NOW)
    assert r.buckets["0-7"] == 1 and r.n_unknown == 1 and r.n_dated == 1


def test_ut_rec_04_unknown_and_insufficient():
    posts = [_aged(i, 3) for i in range(4)] + [make_posting(9, created=None)]
    r = compute_recency(posts, FROZEN_NOW)
    assert r.n_dated == 4 and r.n_unknown == 1 and r.insufficient
    assert r.median_age_days is None and r.bucket_pct == {} and r.share_within_7d is None
    r5 = compute_recency(posts + [_aged(10, 5)], FROZEN_NOW)
    assert not r5.insufficient and r5.n_dated == 5
    assert sum(r5.bucket_pct.values()) == 100.0  # unknown excluded from the percentages


def test_stale_share_needs_20_and_ignores_61_90():
    posts = [_aged(i, 35) for i in range(7)] + [_aged(100 + i, 5) for i in range(13)]
    r = compute_recency(posts, FROZEN_NOW)
    assert r.stale_n_window == 20 and r.stale_share == 35.0
    r_old = compute_recency(posts + [_aged(200 + i, 75) for i in range(10)], FROZEN_NOW)
    assert r_old.stale_share == 35.0 and r_old.stale_n_window == 20
    r19 = compute_recency(posts[:19], FROZEN_NOW)
    assert r19.stale_share is None and r19.stale_n_window == 19


def test_evidence_most_recent_first():
    posts = [_aged(i, 20 - i) for i in range(15)]
    r = compute_recency(posts, FROZEN_NOW)
    assert len(r.evidence_ids) == 10 and r.evidence_ids[0] == "job-14"

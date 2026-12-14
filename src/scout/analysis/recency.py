"""Recency and age distribution (PRD §4.6D metric 2; `stale` input of §4.7)."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timedelta, timezone

from scout.constants import (
    MAX_EVIDENCE_IDS,
    RECENCY_BUCKETS,
    RECENCY_MIN_DATED,
    STALE_MIN_DATED,
    STALE_WINDOW_DAYS,
)
from scout.schemas import Posting, RecencyStats

OVERFLOW_BUCKET = ">90"
_STALE_BUCKET = next(b for b in RECENCY_BUCKETS if b[1] > 30)   # the "31-60" bucket


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def age_days(created: datetime | None, run_timestamp: datetime) -> int | None:
    """floor((run - created) / 1 day); up to 1 day in the future -> 0; further or missing -> None."""
    if created is None:
        return None
    delta = _utc(run_timestamp) - _utc(created)
    if delta < timedelta(0):
        return 0 if delta >= timedelta(days=-1) else None
    return math.floor(delta.total_seconds() / 86400)


def _bucket(age: int) -> str:
    for name, lo, hi in RECENCY_BUCKETS:
        if lo <= age <= hi:
            return name
    return OVERFLOW_BUCKET


def compute_recency(postings: list[Posting], run_timestamp: datetime) -> RecencyStats:
    """Bucket counts/percent of dated postings, median age, 7-day share, stale share (§4.6D, §4.7)."""
    buckets = {name: 0 for name, _, _ in RECENCY_BUCKETS}
    dated: list[tuple[int, str]] = []
    n_unknown = 0
    for p in postings:
        age = age_days(p.created, run_timestamp)
        if age is None:
            n_unknown += 1
            continue
        dated.append((age, p.id))
        b = _bucket(age)
        buckets[b] = buckets.get(b, 0) + 1

    n_dated = len(dated)
    ages = [a for a, _ in dated]
    window = [a for a in ages if a <= STALE_WINDOW_DAYS]
    _, s_lo, s_hi = _STALE_BUCKET
    stale = (round(100 * sum(1 for a in window if s_lo <= a <= s_hi) / len(window), 1)
             if len(window) >= STALE_MIN_DATED else None)
    insufficient = n_dated < RECENCY_MIN_DATED
    first_hi = RECENCY_BUCKETS[0][2]
    return RecencyStats(
        buckets=buckets,
        bucket_pct={} if insufficient else {k: round(100 * v / n_dated, 1) for k, v in buckets.items()},
        median_age_days=None if insufficient else float(statistics.median(ages)),
        share_within_7d=None if insufficient else round(100 * sum(1 for a in ages if a <= first_hi) / n_dated, 1),
        n_dated=n_dated,
        n_unknown=n_unknown,
        stale_share=stale,
        stale_n_window=len(window),
        insufficient=insufficient,
        evidence_ids=[pid for _, pid in sorted(dated)][:MAX_EVIDENCE_IDS],
    )

"""Seniority distribution and scoping (PRD §4.6D "Seniority", R11).

Scoping: demand and skills use the requested level when >= SENIORITY_MIN_N (10) postings are
at it; pay when >= SENIORITY_MIN_N_PAY (5) salaries are. Otherwise all levels + a note.
"""

from __future__ import annotations

from scout.schemas import Posting, PostingLabel, SeniorityStats

LEVELS: tuple[str, ...] = ("intern", "junior", "mid", "senior", "lead", "unspecified")


def _level(p: Posting, labels: dict[str, PostingLabel]) -> str:
    lb = labels.get(p.id)
    return lb.seniority if lb is not None else "unspecified"


def compute_seniority(relevant: list[Posting], labels: dict[str, PostingLabel],
                      requested: str | None) -> SeniorityStats:
    """Distribution of R across intern..lead + unspecified (every key present)."""
    dist = {lv: 0 for lv in LEVELS}
    for p in relevant:
        dist[_level(p, labels)] += 1
    return SeniorityStats(distribution=dist, requested=requested,
                          n_at_requested=dist.get(requested, 0) if requested else 0)


def scope_by_seniority(relevant: list[Posting], labels: dict[str, PostingLabel], requested: str | None,
                       min_n: int) -> tuple[list[Posting], bool]:
    """(scope, fallback_used): postings at the requested level if >= min_n of them, else all of R."""
    if not requested:
        return list(relevant), False
    at = [p for p in relevant if _level(p, labels) == requested]
    if len(at) >= min_n:
        return at, False
    return list(relevant), True


def fallback_note(dimension: str, k: int) -> str:
    """The note shown when a seniority fallback is used, e.g. "pay from all levels (n at the requested level = 3)"."""
    return f"{dimension} from all levels (n at the requested level = {k})"

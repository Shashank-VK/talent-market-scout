"""Demand metric 1: funnel counts and the market total of a single primary query (PRD §4.6D, R7)."""

from __future__ import annotations

from scout.constants import COUNTRY_NAMES
from scout.schemas import DemandStats, SearchPlan, TotalObs

TOTAL_UNAVAILABLE = "market total unavailable"


def _norm(s: str | None) -> str:
    return " ".join((s or "").casefold().split())


def _page(obs: TotalObs) -> int | None:
    """Page from the query key `country|title|where|page|days|title_only` (None if unparseable)."""
    parts = obs.query_key.split("|")
    try:
        return int(parts[3]) if len(parts) >= 4 else None
    except ValueError:
        return None


def primary_total(market_totals: list[TotalObs], search_plan: SearchPlan | None) -> TotalObs | None:
    """The primary query: title variant 1, the final plan's geography, page 1, latest pass. Never summed."""
    if search_plan is None or not search_plan.title_variants:
        return None
    title, where = _norm(search_plan.title_variants[0]), _norm(search_plan.location)
    matches = [o for o in market_totals
               if _norm(o.title) == title and _norm(o.where) == where and _page(o) in (1, None)]
    if not matches:
        return None
    last_pass = max(o.pass_no for o in matches)
    return [o for o in matches if o.pass_no == last_pass][-1]


def compute_demand(*, retrieved: int, unique: int, duplicates_removed: int, missing_id_removed: int,
                   multi_location_merged: int, screened: int, relevant: int, market_totals: list[TotalObs],
                   search_plan: SearchPlan | None, source_name: str) -> DemandStats:
    """Funnel + source total with its scope label, or None + "market total unavailable" (JSearch)."""
    obs = primary_total(market_totals, search_plan)
    total = scope = None
    note: str | None = TOTAL_UNAVAILABLE
    if obs is not None and obs.count is not None and search_plan is not None:
        area = obs.where or COUNTRY_NAMES.get(search_plan.country, search_plan.country.upper())
        total = obs.count
        scope = f"{source_name} lists ~{obs.count:,} for '{obs.title}' in {area}, last {obs.max_days_old} days"
        note = None
    return DemandStats(
        retrieved=retrieved, unique=unique, duplicates_removed=duplicates_removed,
        missing_id_removed=missing_id_removed, multi_location_merged=multi_location_merged,
        screened=screened, relevant=relevant, source_total=total, source_total_scope=scope, note=note,
    )

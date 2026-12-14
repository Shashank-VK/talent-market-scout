"""UT-DEM-01..03: funnel counts and the single primary market total (PRD §4.6D metric 1, R7)."""

from __future__ import annotations

from scout.analysis.demand import TOTAL_UNAVAILABLE, compute_demand
from scout.schemas import SearchPlan, TotalObs

PLAN = SearchPlan(title_variants=["Data Analyst", "BI Analyst"], location="Karnataka", date_range=90,
                  target_postings=60, country="in", broaden_level=1)


def _obs(title, where, page, count, pass_no=1, days=60):
    return TotalObs(query_key=f"in|{title.lower()}|{(where or '').lower()}|{page}|{days}|1", count=count,
                    pass_no=pass_no, title=title, where=where, max_days_old=days)


def _demand(totals, plan=PLAN, source="Adzuna"):
    return compute_demand(retrieved=120, unique=100, duplicates_removed=15, missing_id_removed=2,
                          multi_location_merged=3, screened=98, relevant=61, market_totals=totals,
                          search_plan=plan, source_name=source)


def test_ut_dem_01_funnel_counts():
    d = _demand([])
    assert (d.retrieved, d.unique, d.duplicates_removed, d.missing_id_removed, d.multi_location_merged,
            d.screened, d.relevant) == (120, 100, 15, 2, 3, 98, 61)


def test_ut_dem_02_single_primary_query_never_summed():
    totals = [
        _obs("Data Analyst", "Bangalore", 1, 900, pass_no=1),          # earlier pass, other area
        _obs("Data Analyst", "Karnataka", 1, 1840, pass_no=2, days=90),  # primary
        _obs("Data Analyst", "Karnataka", 2, 1840, pass_no=2, days=90),  # page 2
        _obs("BI Analyst", "Karnataka", 1, 500, pass_no=2, days=90),     # variant 2
    ]
    d = _demand(totals)
    assert d.source_total == 1840
    assert d.source_total_scope == "Adzuna lists ~1,840 for 'Data Analyst' in Karnataka, last 90 days"
    assert d.note is None


def test_country_wide_scope_label():
    plan = PLAN.model_copy(update={"location": None})
    d = _demand([_obs("Data Analyst", None, 1, 5000, pass_no=3)], plan=plan)
    assert d.source_total == 5000 and "in India" in d.source_total_scope


def test_ut_dem_03_missing_total_unavailable():
    d = _demand([_obs("Data Analyst", "Karnataka", 1, None, pass_no=2)], source="JSearch")
    assert d.source_total is None and d.source_total_scope is None and d.note == TOTAL_UNAVAILABLE
    assert _demand([]).note == TOTAL_UNAVAILABLE
    assert _demand([_obs("Data Analyst", "Karnataka", 1, 10)], plan=None).note == TOTAL_UNAVAILABLE

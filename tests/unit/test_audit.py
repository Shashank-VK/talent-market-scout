"""UT-AUD-01…06: typed number audit (PRD §4.8F)."""

from __future__ import annotations

from scout.analysis.audit import allowed_values, audit_texts, check_recommendations, extract_numbers
from scout.schemas import (
    AltTitle,
    DemandStats,
    EmployerCount,
    EmployerStats,
    MarketAnalytics,
    OutlookResult,
    Recommendations,
    RecencyStats,
    SalaryBand,
    SalaryStats,
    SeniorityStats,
    SkillCount,
    SkillStats,
)

YEAR = 2026


def analytics(**over) -> MarketAnalytics:
    base = dict(
        demand=DemandStats(retrieved=140, unique=118, screened=118, relevant=97),
        recency=RecencyStats(buckets={"0-7": 40, "8-14": 30}, bucket_pct={"0-7": 41.2, "8-14": 30.9},
                             median_age_days=11.0, share_within_7d=41.2, n_dated=97,
                             stale_share=12.4, insufficient=False),
        employers=EmployerStats(top_direct=[EmployerCount(name="Acme", count=9, share=9.3)],
                                distinct_direct_employers=25, top1_share=9.3, agency_share=14.4,
                                undisclosed_share=3.1, insufficient=False),
        salary=SalaryStats(currency="INR", n_relevant=97, n_disclosed=44, disclosure_pct=45.4, n_used=42,
                           median=1_250_000, p25=900_000, p75=1_600_000, insufficient=False,
                           distinct_employers_used=9),
        skills=SkillStats(scope_n=95, top=[SkillCount(name="SQL", count=40, share=42.1),
                                           SkillCount(name="Python", count=33, share=34.7)],
                          top_skills_for_jd=["SQL", "Python"], insufficient=False,
                          distinct_employers_in_scope=24),
        seniority=SeniorityStats(distribution={"mid": 50, "senior": 20, "unspecified": 27}),
        outlook=OutlookResult(label="Competitive", row=2, confidence="High", confidence_reason="High: x",
                              reason_template="x", n=97, stale=12.4, direct_employers=25),
        insight_skeletons=[],
        suggested_title="Data Analyst",
        suggested_title_count=61,
        alternative_titles=[AltTitle(title="Business Analyst", posting_count=12)],
    )
    base.update(over)
    return MarketAnalytics(**base)


def test_aud_01_invented_number_caught():
    issues = audit_texts({"summary": "We found 97 relevant postings from 37 employers."}, analytics(), YEAR)
    assert issues == ["summary: 37 not found in analytics counts"]


def test_aud_02_tolerance_two_percent():
    a = analytics()
    assert audit_texts({"s": "a median of ₹12,70,000"}, a, YEAR) == []        # +1.6%
    assert audit_texts({"s": "a median of ₹13,00,000"}, a, YEAR) != []        # +4%
    assert audit_texts({"s": "42% mention SQL"}, a, YEAR) == []               # 42.1 within 1
    assert audit_texts({"s": "44% mention SQL"}, a, YEAR) != []


def test_aud_03_published_phrases_pass():
    text = ("The middle 50% of pay sits in the band; postings from the last 60 days, few older than "
            "30 days, and 15 employers is our cut-off, with 31-60 days counting as stale. Top 5 skills in 2026.")
    assert audit_texts({"statement": text}, analytics(), YEAR) == []


def test_aud_04_lakh_and_k_parsing():
    toks = {t.raw: (t.value, t.unit) for t in extract_numbers("12.5 L, 12.5 lakh, 120k, 1.2 Cr, $95,000, 2M")}
    assert toks["12.5 L"] == (1_250_000, "currency")
    assert toks["12.5 lakh"] == (1_250_000, "currency")
    assert toks["120k"] == (120_000, "currency")
    assert toks["1.2 Cr"] == (12_000_000, "currency")
    assert toks["$95,000"] == (95_000, "currency")
    assert toks["2M"] == (2_000_000, "currency")
    assert audit_texts({"r": "Offer around 12.5 L, P75 is 16 lakh."}, analytics(), YEAR) == []
    units = [t.unit for t in extract_numbers("45% of 10 roles, 3 days, 7 percent, 95,000 USD")]
    assert units == ["percent", "count", "days", "percent", "currency"]


def test_aud_04b_recommendations_equal_analytics():
    a = analytics()
    band = SalaryBand(currency="INR", p25=900_000, median=1_250_000, p75=1_600_000, n_used=42)
    good = Recommendations(suggested_job_title="data analyst", recommended_salary_band=band,
                           top_skills_for_jd=["SQL", "Python"],
                           alternative_titles=[AltTitle(title="Business Analyst", posting_count=12)],
                           rationale="r")
    assert check_recommendations(good, a) == []
    bad = good.model_copy(update={"suggested_job_title": "Analyst", "top_skills_for_jd": ["Python"],
                                  "recommended_salary_band": band.model_copy(update={"median": 1_300_000})})
    assert len(check_recommendations(bad, a)) == 3
    none_band = good.model_copy(update={"recommended_salary_band": None, "salary_band_note": "n/a"})
    assert check_recommendations(none_band, a) == ["recommendations: salary band missing although analytics has one"]


def test_aud_05_sixty_percent_require_sql_fails():
    issues = audit_texts({"summary": "60% require SQL."}, analytics(), YEAR)
    assert issues == ["summary: 60% not found in analytics percents"]


def test_aud_06_currency_never_matches_count():
    a = analytics()
    allowed = allowed_values(a, YEAR)
    assert 97.0 in allowed["count"] and 97.0 not in allowed["currency"]
    assert audit_texts({"s": "97 postings"}, a, YEAR) == []
    assert audit_texts({"s": "pay starts at $97"}, a, YEAR) == ["s: $97 not found in analytics currency values"]
    assert audit_texts({"s": "60 postings"}, a, YEAR) == []        # TARGET_POSTINGS constant, count class
    assert audit_texts({"s": "60 days"}, a, YEAR) == []


def test_aud_07_bare_number_never_matches_published_constant():
    """Review fix: a bare "90" (the broadened window) is not a free pass without its unit."""
    a = analytics()
    assert 90.0 not in allowed_values(a, YEAR)["bare"]
    assert audit_texts({"s": "90 require SQL"}, a, YEAR) != []
    assert audit_texts({"s": "3 skills stand out"}, a, YEAR) == []   # 1-10 still pass bare

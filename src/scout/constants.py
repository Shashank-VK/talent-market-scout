"""Every published threshold in one place (PRD §4.3, §4.6, §4.7).

The number audit (analysis/audit.py) treats these as "published constants":
each passes only in its own unit class (percent / count / days / currency).
"""

from __future__ import annotations

from typing import Final, Literal

# ---- Countries -------------------------------------------------------------
CountryCode = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
]
SUPPORTED_COUNTRIES: Final[tuple[str, ...]] = (
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
)
COUNTRY_CURRENCY: Final[dict[str, str]] = {
    "gb": "GBP", "us": "USD", "ca": "CAD", "au": "AUD", "nz": "NZD", "in": "INR",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR",
}
COUNTRY_NAMES: Final[dict[str, str]] = {
    "gb": "United Kingdom", "us": "United States", "at": "Austria", "au": "Australia",
    "be": "Belgium", "br": "Brazil", "ca": "Canada", "ch": "Switzerland", "de": "Germany",
    "es": "Spain", "fr": "France", "in": "India", "it": "Italy", "mx": "Mexico",
    "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland", "sg": "Singapore", "za": "South Africa",
}

# ---- Clarification (§4.3) ----------------------------------------------------
MAX_CLARIFY: Final = 2              # pauses
MAX_QUESTIONS: Final = 3            # per pause (spec: 1-3)
MAX_REQUEST_CHARS: Final = 1000
MAX_ANSWER_CHARS: Final = 300

# ---- Search / budget (§4.3, §4.5) -------------------------------------------
TARGET_POSTINGS: Final = 60         # relevant postings; a constant, never chosen by the LLM
MAX_BROADEN: Final = 2
API_CALL_BUDGET: Final = 9          # logical tool calls per run
CALLS_PER_PASS: Final = 3
FETCH_TURNS_PER_PASS: Final = 4
FIRST_PASS_WINDOW_DAYS: Final = 60  # [APPROVED A-34]
BROADEN_WINDOW_DAYS: Final = 90
ALLOWED_WINDOWS: Final[tuple[int, ...]] = (30, 60, 90)
MAX_PAGE: Final = 5
MAX_TITLE_VARIANTS: Final = 4
TOOL_MESSAGE_MAX_CHARS: Final = 1000
SNIPPET_MAX_CHARS: Final = 1500     # JSearch descriptions trimmed for the labeller
ADZUNA_SNIPPET_MAX_CHARS: Final = 500
PAY_TEXT_MAX_CHARS: Final = 300

# ---- JSearch (probe log, research/26) ---------------------------------------
JSEARCH_PAGES_PER_CALL: Final = 3   # 10 postings per page, 1 quota unit per page
JSEARCH_PAGE_SIZE: Final = 10
ADZUNA_PAGE_SIZE: Final = 50

# ---- HTTP client (§4.5) ------------------------------------------------------
HTTP_CONNECT_TIMEOUT_S: Final = 5.0
HTTP_READ_TIMEOUT_S: Final = 60.0
HTTP_RETRIES: Final = 2
RETRY_AFTER_CAP_S: Final = 30.0
THROTTLE_SECONDS: Final[dict[str, float]] = {"jsearch": 1.0, "adzuna": 2.5}
CACHE_TTL_HOURS: Final = 24

# ---- Screening (§4.3) ---------------------------------------------------------
BATCH_SIZE: Final = 15              # A-10: 15 for Muse models, 25 only if the spot check holds
MAX_CONCURRENCY: Final = 4
MAX_SKILLS_PER_POSTING: Final = 15

# ---- Analytics (§4.6, §4.7) ---------------------------------------------------
THIN_DATA_N: Final = 10             # relevant < 10 -> Low everywhere (S1)
SENIORITY_MIN_N: Final = 10         # demand/skills seniority scope
SENIORITY_MIN_N_PAY: Final = 5
SALARY_MIN_N: Final = 5             # n_used < 5 -> no band
OUTLIER_MIN_N: Final = 10
OUTLIER_IQR_K: Final = 3
HOURS_PER_YEAR: Final = 2080
DAYS_PER_YEAR: Final = 260
WEEKS_PER_YEAR: Final = 52
MONTHS_PER_YEAR: Final = 12
RECENCY_BUCKETS: Final[tuple[tuple[str, int, int], ...]] = (
    ("0-7", 0, 7), ("8-14", 8, 14), ("15-30", 15, 30), ("31-60", 31, 60), ("61-90", 61, 90),
)
RECENCY_MIN_DATED: Final = 5
TOP_EMPLOYERS_N: Final = 5
AGENCY_FLAG_SHARE: Final = 0.5      # employer is an agency if >= 50% of its postings are flagged
TOP_SKILLS_N: Final = 10
JD_SKILLS_N: Final = 5
JD_SKILL_MIN_COUNT: Final = 3       # 2 when the scope has < 15 postings
JD_SKILL_SMALL_SCOPE: Final = 15
SUGGESTED_TITLE_MIN_COUNT: Final = 3
MAX_ALT_TITLES: Final = 3
MAX_EVIDENCE_IDS: Final = 10

# Confidence (§4.7)
CONF_HIGH_N: Final = 60
CONF_MED_N: Final = 25
CONF_HIGH_EMPLOYERS: Final = 15
CONF_MED_EMPLOYERS: Final = 5
CONF_TOP1_SHARE_MAX: Final = 30.0   # percent
CONF_UNKNOWN_DATE_MAX: Final = 10.0  # percent
CONF_UNDISCLOSED_MAX: Final = 20.0  # percent
PAY_HIGH_N: Final = 30
PAY_MED_N: Final = 10
PAY_HIGH_EMPLOYERS: Final = 5
PAY_MED_EMPLOYERS: Final = 3
PAY_MAX_EMPLOYER_SHARE: Final = 50.0  # percent
PAY_DISCLOSURE_MIN: Final = 25.0    # percent
SKIPPED_BATCH_SHARE_CAP: Final = 20.0  # percent

# Outlook (§4.7)
STALE_THRESHOLD: Final = 35.0       # percent of dated postings aged 31-60 days
STALE_MIN_DATED: Final = 20
STALE_WINDOW_DAYS: Final = 60
STALE_ROW_ENABLED: Final = True     # probe: oldest ads ~31 days with date_posted=all (assumption)
COMPETITIVE_EMPLOYERS: Final = 15
AGENCY_BRANCH_EMPLOYERS: Final = 8
AGENCY_BRANCH_SHARE: Final = 35.0   # percent
AGENCY_BRANCH_MIN_N: Final = 30
NEAR_STALE: Final[tuple[float, float]] = (30.0, 40.0)
NEAR_EMPLOYERS: Final[tuple[int, int]] = (12, 18)
OUTLOOK_HIGH_AGENCY_MAX: Final = 50.0  # percent
THIN_PREFIX: Final = "Insufficient postings (n={n}) to tell low demand from scarce talent; directional only"
OUTLOOK_CAVEAT: Final = "Demand-side proxy from job postings; no candidate-supply data"

# ---- Brief (§4.8) -------------------------------------------------------------
SUMMARY_MAX_CHARS: Final = 600
STATEMENT_MAX_CHARS: Final = 300
REASON_MAX_CHARS: Final = 160
RATIONALE_MAX_CHARS: Final = 300
NARRATIVE_ATTEMPTS: Final = 2
AUDIT_TOLERANCE: Final = 0.02
SALARY_BAND_LABEL: Final = "P25 market followers · P50 market payers · P75 market leaders"

# ---- LLM max_tokens per node (§4.2; reasoning tokens count) ------------------
MAX_TOKENS: Final[dict[str, int]] = {
    "intake": 4000, "assess": 4000, "plan": 4000, "fetch": 4000,
    "screen": 12000, "brief": 8000,
}
EFFORT: Final[dict[str, str]] = {
    "intake": "low", "assess": "low", "plan": "low", "fetch": "low",
    "screen": "low", "brief": "medium",
}

# Values the number audit accepts as published constants, by unit class.
PUBLISHED_CONSTANTS: Final[dict[str, tuple[float, ...]]] = {
    "days": (7, 8, 14, 15, 30, 31, 60, 61, 90, FIRST_PASS_WINDOW_DAYS, BROADEN_WINDOW_DAYS),
    "percent": (STALE_THRESHOLD, 25.0, 50.0, AGENCY_BRANCH_SHARE, CONF_TOP1_SHARE_MAX),
    "count": (TARGET_POSTINGS, COMPETITIVE_EMPLOYERS, AGENCY_BRANCH_EMPLOYERS, CONF_MED_N,
              CONF_HIGH_N, THIN_DATA_N, API_CALL_BUDGET),
    "currency": (),
}

"""Every Pydantic model shared across nodes (PRD §4.1, §4.4, §4.5, §4.8).

FROZEN CONTRACT for the parallel build: agents read this file, never edit it.
Request a change from the lead.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from scout.constants import (
    MAX_ANSWER_CHARS,
    MAX_EVIDENCE_IDS,
    MAX_QUESTIONS,
    MAX_SKILLS_PER_POSTING,
    MAX_TITLE_VARIANTS,
    RATIONALE_MAX_CHARS,
    REASON_MAX_CHARS,
    SALARY_BAND_LABEL,
    STATEMENT_MAX_CHARS,
    SUMMARY_MAX_CHARS,
    CountryCode,
)

Seniority = Literal["intern", "junior", "mid", "senior", "lead"]
WorkMode = Literal["remote", "hybrid", "onsite"]
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["hour", "day", "week", "month", "year", "unspecified"]
Dimension = Literal["demand", "recency", "employers", "compensation", "skills", "seniority", "outlook"]
MetricUnit = Literal["postings", "percent", "days", "currency_per_year", "employers"]
ExecutionStatus = Literal[
    "running", "completed", "completed_with_warnings", "cancelled",
    "stopped_not_a_job", "stopped_unsupported_market", "failed",
]
CountryResolution = Literal["explicit", "alias", "llm_inferred", "stored_default", "answer", "unresolved"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Run issues
# =============================================================================
class RunIssue(BaseModel):
    code: str                       # e.g. THIN_DATA_RETRIES_EXHAUSTED, INVALID_RESUME
    message: str


# =============================================================================
# Postings (§4.5) — the state record, source-independent
# =============================================================================
class Posting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location_display: str = ""
    location_area: list[str] = Field(default_factory=list)  # broad -> narrow, e.g. ["IN","Karnataka","Bengaluru"]
    snippet: str = ""               # HTML-stripped; <= SNIPPET_MAX_CHARS (JSearch) / 500 (Adzuna)
    pay_text: str | None = None     # sentence(s) around a pay mention, <= 300 chars (JSearch: pay lives in text)
    salary_snippet: str | None = None  # snippet of a duplicate that donated its salary (dedupe fills this)
    created: datetime | None = None  # UTC
    created_raw: str | None = None
    url: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None   # source-given ISO code, used first in §4.6B
    salary_period: PayPeriod | None = None  # source-given period, used first in §4.6B
    salary_is_predicted: bool = False
    contract_time: str | None = None
    category: str | None = None
    is_remote: bool | None = None
    publisher: str | None = None
    source: Literal["jsearch", "adzuna", "fixture"] = "fixture"
    query_key: str = ""
    fetched_pass: int = 1


def salary_signature(p: Posting) -> str:
    """Salary signature stored in `screened_ids` (§4.3 dispatch_batches): re-screen when it changes."""
    return f"{p.salary_min}|{p.salary_max}|{1 if p.pay_text else 0}"


class PostingForLLM(BaseModel):
    """What one screening worker sees for one posting (no ids from the source)."""
    pid: str                        # local id P01..P25
    title: str
    company: str | None = None
    location_display: str = ""
    snippet: str = ""
    pay_text: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None


class FetchRecord(BaseModel):
    """One `search_jobs` call (the prompt's `search_parameters`)."""
    pass_no: int = Field(alias="pass")
    query_key: str                  # normalised (country|title|where|page|days|title_only)
    title: str
    country: str
    where: str | None = None
    page: int = 1
    max_days_old: int = 60
    title_only: bool = True
    counted: bool                   # consumed one unit of budget
    ok: bool                        # source answered with a results list
    cached: bool = False
    fetched_count: int = 0
    new_ids: int = 0
    has_more_pages: bool = False
    http_attempts: int = 0          # real HTTP requests incl. retries (0 on cache hit / refusal)
    error_code: str | None = None
    warnings: list[str] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True)


class TotalObs(BaseModel):
    query_key: str
    count: int | None               # None when the source has no total (JSearch)
    pass_no: int
    title: str
    where: str | None = None
    max_days_old: int = 60


# =============================================================================
# Screening (§4.2 N8)
# =============================================================================
class PostingLabel(BaseModel):
    pid: str
    relevance: Literal["relevant", "adjacent", "irrelevant"]
    relevance_reason: str = Field("", max_length=120)
    skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_PER_POSTING)
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unspecified"] = "unspecified"
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    is_agency: bool = False
    pay_period: PayPeriod = "unspecified"

    @field_validator("relevance_reason", mode="before")
    @classmethod
    def _trim_reason(cls, v: object) -> object:
        return v[:120] if isinstance(v, str) else v

    @field_validator("skills", mode="before")
    @classmethod
    def _trim_skills(cls, v: object) -> object:
        return list(v)[:MAX_SKILLS_PER_POSTING] if isinstance(v, list) else v


class BatchLabels(BaseModel):
    labels: list[PostingLabel] = Field(min_length=1, max_length=25)


class BatchInput(BaseModel):
    """Private `Send` payload for one screen_batch worker (not a state field)."""
    batch_id: str
    postings: list[PostingForLLM]
    id_map: dict[str, str]          # pid -> source posting id
    role: str
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    salary_sigs: dict[str, str] = Field(default_factory=dict)  # source id -> salary signature


class BatchError(BaseModel):
    batch_id: str
    posting_ids: list[str]
    reason: str


# =============================================================================
# Intake / clarification (§4.4, §4.8 LLM-facing)
# =============================================================================
GateKind = Literal["hiring", "greeting", "off_topic", "unclear"]


class GateVerdict(BaseModel):
    """`gate_request` classifier output (small model): is this a hiring-market request?"""
    kind: GateKind
    reason: str = Field("", max_length=200)


class GateReply(BaseModel):
    """`gate_request` reply (reasoning model) for a greeting or an off-topic message."""
    reply: str


class IntakeParse(BaseModel):
    role: str | None = None
    location: str | None = None
    country: CountryCode | None = None
    parent_region: str | None = Field(None, max_length=60)
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    currency: str | None = None
    multiple_roles: bool = False
    not_a_job: bool = False
    contradictions: list[str] = Field(default_factory=list, max_length=3)


class ClarifyingQuestion(BaseModel):
    id: Literal["q1", "q2", "q3"]
    text: str = Field(max_length=200)
    reason_code: str
    options: list[str] = Field(default_factory=list, max_length=6)
    default_assumption: str = Field(max_length=120)


class ClarificationCheck(BaseModel):
    needs_clarification: bool
    reason: str = ""
    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=MAX_QUESTIONS)
    default_assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _bounds(self) -> "ClarificationCheck":
        if self.needs_clarification and not (1 <= len(self.questions) <= MAX_QUESTIONS):
            raise ValueError("needs_clarification requires 1-3 questions")
        return self


class ResolvedRequest(BaseModel):
    role: str
    location: str | None = None
    country: CountryCode | None = None
    parent_region: str | None = Field(None, max_length=60)
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    unresolved: list[str] = Field(default_factory=list)


class QAPair(BaseModel):
    question: str
    answer: str = ""
    answered: bool = False
    default_applied: str | None = None
    question_id: str | None = None
    attempt: int = 1


class RequestEcho(BaseModel):
    role: str | None = None
    location: str | None = None
    country: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    requested_currency: str | None = None
    budget_note: str | None = None


class ClarificationInterrupt(_Strict):
    kind: Literal["clarification", "widen_area", "plan_review"] = "clarification"
    thread_id: str
    nonce: str
    attempt: int = Field(ge=1, le=2)
    request_echo: RequestEcho
    questions: list[ClarifyingQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS)
    actions: list[Literal["answer", "skip", "cancel"]] = Field(default_factory=lambda: ["answer", "skip", "cancel"])


class ClarificationResume(_Strict):
    nonce: str
    action: Literal["answer", "skip", "cancel"]
    answers: dict[str, str] = Field(default_factory=dict)

    @field_validator("answers")
    @classmethod
    def _answers(cls, v: dict[str, str]) -> dict[str, str]:
        for k, a in v.items():
            if k not in ("q1", "q2", "q3"):
                raise ValueError(f"unknown question id {k!r}")
            if len(a) > MAX_ANSWER_CHARS:
                raise ValueError(f"answer to {k} exceeds {MAX_ANSWER_CHARS} chars")
        return v


def make_nonce(thread_id: str, attempts: int) -> str:
    return f"{thread_id}:clarify:{attempts}"


# =============================================================================
# Planning (§4.8)
# =============================================================================
class PlanDraft(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=MAX_TITLE_VARIANTS)
    alternate_titles: list[str] = Field(default_factory=list, max_length=4)


class SearchPlan(BaseModel):
    """Built by Python (never an LLM schema). The four PDF fields are explicit."""
    title_variants: list[str] = Field(min_length=1, max_length=MAX_TITLE_VARIANTS + 2)
    location: str | None            # None = country-wide (`where` omitted)
    date_range: int                 # days: 60 on pass 1, 90 when broadened
    target_postings: int            # = TARGET_POSTINGS
    country: CountryCode
    title_only: bool = True
    broaden_level: int = Field(0, ge=0, le=2)
    alternate_titles: list[str] = Field(default_factory=list)
    widened_from: str | None = None  # set at level 2 when the area was widened


# =============================================================================
# Analytics (§4.6-4.7) — produced by analysis/*, consumed by write_brief
# =============================================================================
class Metric(BaseModel):
    name: str
    value: float | int | str
    unit: MetricUnit


class DemandStats(BaseModel):
    retrieved: int = 0
    unique: int = 0
    duplicates_removed: int = 0
    missing_id_removed: int = 0
    multi_location_merged: int = 0
    screened: int = 0
    relevant: int = 0
    source_total: int | None = None
    source_total_scope: str | None = None
    note: str | None = None         # "market total unavailable" etc.


class RecencyStats(BaseModel):
    buckets: dict[str, int] = Field(default_factory=dict)       # keys from RECENCY_BUCKETS
    bucket_pct: dict[str, float] = Field(default_factory=dict)  # % of dated, 1 decimal
    median_age_days: float | None = None
    share_within_7d: float | None = None   # percent
    n_dated: int = 0
    n_unknown: int = 0
    stale_share: float | None = None       # percent aged 31-60 among dated <= 60 days; None if < 20 such
    stale_n_window: int = 0
    insufficient: bool = True
    evidence_ids: list[str] = Field(default_factory=list)


class EmployerCount(BaseModel):
    name: str
    count: int
    share: float                    # percent of relevant postings


class EmployerStats(BaseModel):
    top_direct: list[EmployerCount] = Field(default_factory=list)
    distinct_direct_employers: int = 0
    top1_share: float = 0.0         # percent of |R|
    agency_share: float = 0.0       # percent of |R|
    undisclosed_share: float = 0.0  # percent of |R|
    agency_names: list[str] = Field(default_factory=list)
    insufficient: bool = True
    evidence_ids: list[str] = Field(default_factory=list)


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    n_relevant: int = 0
    n_disclosed: int = 0
    disclosure_pct: float = 0.0
    n_used: int = 0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    iqr: float | None = None
    min: float | None = None
    max: float | None = None
    insufficient: bool = True
    exclusions: dict[str, int] = Field(default_factory=dict)  # PREDICTED, MISSING, INVALID, AMBIGUOUS_PERIOD, FOREIGN_CURRENCY, OUT_OF_BOUNDS, OUTLIER
    period_conflicts: int = 0
    seniority_fallback: bool = False
    seniority_note: str | None = None
    distinct_employers_used: int = 0
    max_employer_share_used: float = 0.0  # percent of n_used
    assumptions: list[str] = Field(default_factory=list)  # e.g. "hourly pay annualised at 2,080 h"
    currency_note: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    name: str
    count: int
    share: float                    # percent of scope


class SkillStats(BaseModel):
    scope_n: int = 0
    top: list[SkillCount] = Field(default_factory=list)
    top_skills_for_jd: list[str] = Field(default_factory=list, max_length=5)
    insufficient: bool = True
    seniority_fallback: bool = False
    distinct_employers_in_scope: int = 0
    evidence_ids: list[str] = Field(default_factory=list)


class SeniorityStats(BaseModel):
    distribution: dict[str, int] = Field(default_factory=dict)  # intern..lead + unspecified
    requested: str | None = None
    n_at_requested: int = 0


class OutlookResult(BaseModel):
    label: OutlookLabel
    row: int                        # 0-4, the rule row that fired
    confidence: Confidence
    confidence_reason: str
    reason_template: str            # deterministic one-line fallback reason (<= 160)
    n: int
    stale: float | None = None      # percent
    direct_employers: int = 0
    agency_share: float = 0.0
    scarce: bool = False
    fetch_stopped: bool = False
    agency_branch: bool = False
    stale_computable: bool = False


class InsightSkeleton(BaseModel):
    id: str                         # demand.volume, recency.age, employers.top, pay.band, skills.top, seniority.mix, outlook
    dimension: Dimension
    confidence: Confidence
    confidence_reason: str
    posting_count: int
    metrics: list[Metric] = Field(default_factory=list)
    evidence_posting_ids: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_IDS)
    caveat: str | None = None
    template_statement: str         # deterministic sentence used when the LLM text fails


class AltTitle(BaseModel):
    title: str
    posting_count: int


class MarketAnalytics(BaseModel):
    demand: DemandStats
    recency: RecencyStats
    employers: EmployerStats
    salary: SalaryStats
    skills: SkillStats
    seniority: SeniorityStats
    outlook: OutlookResult
    insight_skeletons: list[InsightSkeleton]
    suggested_title: str
    suggested_title_count: int = 0
    alternative_titles: list[AltTitle] = Field(default_factory=list)
    snippets_only: bool = False     # source returns snippets only (Adzuna) -> skills cap


# =============================================================================
# Narrative (LLM) and the final brief (§4.8)
# =============================================================================
class InsightStatement(BaseModel):
    id: str                         # an insight skeleton id, e.g. demand.volume
    statement: str


class BriefNarrative(BaseModel):
    """LLM narrative. `statements` is a list (strict json_schema rejects free-form dicts; live probe),
    but a dict {insight_id: sentence} is accepted on input for convenience."""
    summary: str
    statements: list[InsightStatement] = Field(default_factory=list)
    outlook_reason: str
    recommendation_rationale: str

    @field_validator("statements", mode="before")
    @classmethod
    def _from_dict(cls, v: object) -> object:
        if isinstance(v, dict):
            return [{"id": k, "statement": s} for k, s in v.items()]
        return v

    def statement_map(self) -> dict[str, str]:
        return {s.id: s.statement for s in self.statements}


_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|approx|U\.S|U\.K|No|Dr|Mr|Ms|Inc|Ltd|Jr|Sr)\.", re.I)


def count_sentences(text: str) -> int:
    """Sentence splitter that ignores dots in numbers ("12.5%"), tech names ("Node.js") and abbreviations."""
    t = _ABBREV.sub(lambda m: m.group(0).replace(".", "§"), text.strip())
    t = re.sub(r"(?<=\w)\.(?=\w)", "§", t)        # Node.js, 12.5, U.S
    parts = [p for p in re.split(r"[.!?]+(?:\s+|$)", t) if p.strip()]
    return len(parts)


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    p25: float
    median: float
    p75: float
    n_used: int
    label: str = SALARY_BAND_LABEL


class Recommendations(BaseModel):
    suggested_job_title: str
    suggested_job_title_posting_count: int = 0
    recommended_salary_band: SalaryBand | None
    salary_band_note: str | None = None
    top_skills_for_jd: list[str] = Field(default_factory=list, max_length=5)
    alternative_titles: list[AltTitle] = Field(default_factory=list, max_length=3)
    rationale: str = Field(max_length=RATIONALE_MAX_CHARS)

    @model_validator(mode="after")
    def _band_note(self) -> "Recommendations":
        if self.recommended_salary_band is None and not self.salary_band_note:
            raise ValueError("salary_band_note is required when the band is null")
        return self


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str = Field(max_length=REASON_MAX_CHARS)

    @field_validator("reason")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if "\n" in v or not v.strip():
            raise ValueError("reason must be one non-empty line")
        return v


class Insight(BaseModel):
    id: str
    dimension: Dimension
    statement: str = Field(max_length=STATEMENT_MAX_CHARS)
    confidence: Confidence
    confidence_reason: str = Field(max_length=REASON_MAX_CHARS)
    posting_count: int = Field(ge=0)
    metrics: list[Metric] = Field(default_factory=list)
    evidence_posting_ids: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_IDS)
    caveat: str | None = None


class SearchScope(BaseModel):
    requested_location: str | None
    searched_location: str | None
    widened: bool = False
    date_window_days: int


class Funnel(BaseModel):
    retrieved: int = 0
    unique: int = 0
    duplicates_removed: int = 0
    missing_id_removed: int = 0
    multi_location_merged: int = 0
    screened: int = 0
    relevant: int = 0
    source_total: int | None = None
    source_total_scope: str | None = None


class RunNotes(BaseModel):
    questions_and_answers: list[QAPair] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions_made: list[str] = Field(default_factory=list)
    funnel: Funnel = Field(default_factory=Funnel)
    search_plans_used: list[SearchPlan] = Field(default_factory=list)
    search_scope: SearchScope | None = None
    broaden_attempts: int = Field(0, ge=0, le=2)
    api_calls: int = 0
    http_requests: int = 0
    salary_exclusions: dict[str, int] = Field(default_factory=dict)
    batch_errors: int = 0
    warnings: list[RunIssue] = Field(default_factory=list)
    errors: list[RunIssue] = Field(default_factory=list)
    currency_note: str | None = None
    budget_note: str | None = None
    models_used: list[str] = Field(default_factory=list)
    date_window_days: int = 60
    thread_id: str = ""


class DataSource(BaseModel):
    name: str                       # "JSearch (Google for Jobs) via RapidAPI" | "The Adzuna API"
    url: str
    attribution_text: str


class MarketBrief(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    generated_at: datetime
    request: RequestEcho
    search_scope: SearchScope
    summary: str = Field(max_length=SUMMARY_MAX_CHARS)
    key_numbers: list[Metric]
    insights: list[Insight] = Field(min_length=1, max_length=12)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    data_source: DataSource

    @field_validator("summary")
    @classmethod
    def _summary_sentences(cls, v: str) -> str:
        n = count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {n}")
        return v

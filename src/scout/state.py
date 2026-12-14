"""Graph state `ScoutState` and its reducers (PRD §4.1). FROZEN CONTRACT.

Reducers:
- overwrite (default): only where exactly one node writes in a super-step.
- append: operator.add on lists.  sum: operator.add on ints.
- merge_by_id: dict union keyed by posting id; idempotent; a later value replaces an earlier one.
- add_messages: LangGraph's message reducer.
"""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import (
    BatchError,
    BriefNarrative,
    ClarifyingQuestion,
    Confidence,
    CountryResolution,
    ExecutionStatus,
    FetchRecord,
    MarketAnalytics,
    MarketBrief,
    Posting,
    PostingLabel,
    QAPair,
    RunIssue,
    SearchPlan,
    Seniority,
    TotalObs,
    WorkMode,
)


def merge_by_id(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Union of two id-keyed dicts; the right (later) value wins. Idempotent."""
    out = dict(left or {})
    out.update(right or {})
    return out


class ScoutState(TypedDict, total=False):
    # ---- Gate (gate_request) ----------------------------------------------
    gate_kind: str | None           # GateKind: hiring / greeting / off_topic / unclear
    assistant_reply: str            # short reply for a greeting / off-topic message (run stops)

    # ---- Intake ---------------------------------------------------------
    user_request: str | None
    role: str | None
    location: str | None
    seniority: Seniority | None
    work_mode: WorkMode | None
    requested_currency: str | None
    country: str | None             # one of SUPPORTED_COUNTRIES
    country_resolution: CountryResolution
    parent_region: str | None
    budget_note: str | None
    user_id: str
    preferences_applied: dict[str, str]
    contradictions: list[str]       # from IntakeParse (R-X2)
    multiple_roles: bool            # from IntakeParse (R-X1)
    not_a_job: bool                 # from IntakeParse (R-X0)

    # ---- Clarification -------------------------------------------------
    is_ambiguous: bool
    ambiguity_reasons: list[str]
    clarifying_questions: list[ClarifyingQuestion]
    questions_and_answers: Annotated[list[QAPair], operator.add]
    clarification_attempts: int
    widen_declined: bool            # user said no to widening the area: go to aggregate
    clarify_action: Literal["answer", "skip", "cancel"] | None
    review_plan: bool                # opt-in: pause after plan_search so the user can approve / edit the plan
    plan_reviewed: bool
    assumptions_made: Annotated[list[str], operator.add]
    confidence_cap: Confidence
    pre_answer_role: str | None     # role/location before the last answer (pivot detection)
    pre_answer_location: str | None

    # ---- Execution -------------------------------------------------------
    thread_id: str
    execution_status: ExecutionStatus
    run_timestamp: datetime
    warnings: Annotated[list[RunIssue], operator.add]
    errors: Annotated[list[RunIssue], operator.add]
    models_used: Annotated[list[str], operator.add]

    # ---- Search plan -----------------------------------------------------
    search_plan: SearchPlan | None
    search_plans_used: Annotated[list[SearchPlan], operator.add]

    # ---- Search / API ------------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]
    fetch_log: Annotated[list[FetchRecord], operator.add]
    search_attempt: int
    broaden_attempts: int
    api_calls_used: Annotated[int, operator.add]
    api_call_budget: int
    fetch_turns_this_pass: int
    pass_message_written: int       # search_attempt for which fetch_agent wrote the pass message
    fatal_fetch_error: str | None
    raw_postings: Annotated[list[Posting], operator.add]
    market_totals: Annotated[list[TotalObs], operator.add]
    retrieved_postings: int
    unique_postings: dict[str, Posting]
    duplicates_removed: int
    missing_id_removed: int
    multi_location_merged: int
    postings_analysed: int

    # ---- Parallel analysis -------------------------------------------------
    batch_results: Annotated[dict[str, PostingLabel], merge_by_id]
    batch_errors: Annotated[list[BatchError], operator.add]
    screened_ids: Annotated[dict[str, str], merge_by_id]
    screened_count: int
    relevant_count: int
    batches_dispatched: int

    # ---- Analytics / output ----------------------------------------------
    analytics: MarketAnalytics | None
    narrative: BriefNarrative | None
    narrative_attempts: int
    audit_issues: list[str]
    market_brief: MarketBrief | None
    export_paths: dict[str, str]

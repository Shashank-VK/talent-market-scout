"""N2 `assess_request`: deterministic rules + LLM backstop, and the answer merge (PRD §4.2 N2, §3.3 B).

Rule order (= severity rank, FR-05): R-X0, R-X1, R-X2, R-C1, R-L0, R-L1, R-L2, R-L3, R-T1.
R-X0 (not a job) short-circuits the others; every other firing rule contributes one question.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scout.constants import COUNTRY_NAMES, MAX_CLARIFY, MAX_QUESTIONS, SUPPORTED_COUNTRIES
from scout.llm import call_structured
from scout.nodes.intake import (
    LocationInfo,
    data_tag,
    norm_key,
    resolve_location,
    split_role_location,
    tables,
)
from scout.prompts import load_prompt
from scout.schemas import ClarificationCheck, ClarifyingQuestion, QAPair, ResolvedRequest, RunIssue
from scout.state import ScoutState

R_X0, R_X1, R_X2 = "R-X0_NOT_A_JOB", "R-X1_MULTIPLE", "R-X2_CONTRADICTION"
R_C1, R_L0, R_L1 = "R-C1_COUNTRY", "R-L0_NO_LOCATION", "R-L1_REGION_ONLY"
R_L2, R_L3, R_T1 = "R-L2_AMBIGUOUS_CITY", "R-L3_REMOTE_NO_COUNTRY", "R-T1_UMBRELLA_TITLE"
LLM_CODE = "LLM_BACKSTOP"
SEVERITY: tuple[str, ...] = (R_X0, R_X1, R_X2, R_C1, R_L0, R_L1, R_L2, R_L3, R_T1, LLM_CODE)
LOCATION_CRITICAL = frozenset({R_C1, R_L0, R_L2, R_L3})   # re-asked while still firing (FR-09)
LOCATION_CODES = frozenset({R_C1, R_L0, R_L1, R_L2, R_L3})
ROLE_CODES = frozenset({R_T1, LLM_CODE})

_SENIORITY_WORDS = frozenset({"senior", "sr", "junior", "jr", "lead", "principal", "staff", "mid", "mid-level",
                              "entry", "entry-level", "level", "intern", "graduate", "trainee", "head", "chief",
                              "associate-level", "experienced", "a", "an"})
_VAGUE = re.compile(r"(?i)^\s*(?:whatever|idk|i don'?t know|dont know|don'?t know|not sure|no idea|any|anything|"
                    r"any(?:one|where)?|doesn'?t matter|does not matter|no preference|you decide|your call|"
                    r"up to you|either|both|all|none|n/?a|na|skip|pass|-+|\?+|\.+|ok|okay|sure|default)\s*[.!]*\s*$")
_DECLINE = re.compile(r"(?i)\b(?:no|nope|none|end|stop|quit|cancel|decline|not interested|end the run)\b")
_WORKMODE_WORDS = re.compile(r"(?i)\b(?:remote|onsite|on-site|hybrid|office|wfh)\b")
_SENIORITY_RE = re.compile(r"(?i)\b(?:intern|junior|graduate|mid|senior|lead|principal|vp|director|head|chief)\b")


def supported_markets_text() -> str:
    return ", ".join(COUNTRY_NAMES[c] for c in SUPPORTED_COUNTRIES)


def _unsupported_message(name: str | None) -> str:
    what = f"The job source doesn't cover {name}." if name else "The location isn't in a market the job source covers."
    return f"{what} Supported markets: {supported_markets_text()}."


NOT_A_JOB_MESSAGE = ("I research hiring markets for a job role in a location, e.g. 'Data Analyst, Bangalore'. "
                     "This request doesn't look like one, so the run has stopped.")


# =============================================================================
# Rules
# =============================================================================
@dataclass
class Finding:
    code: str
    text: str
    default: str
    options: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


def is_umbrella(role: str | None) -> str | None:
    """Return the umbrella key if the role (minus seniority words) is an umbrella title (R-T1)."""
    if not role:
        return None
    words = [w for w in re.split(r"[\s/]+", norm_key(role)) if w and w not in _SENIORITY_WORDS]
    if not words:
        return None
    key = " ".join(words)
    umb = tables().umbrella
    if key in umb:
        return key
    if key.endswith("s") and key[:-1] in umb:
        return key[:-1]
    return None


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def evaluate_rules(f: dict[str, Any], info: LocationInfo, *, suppress_l1: bool = False) -> list[Finding]:
    """Deterministic rules on the request fields (N2). Pure; order = severity."""
    role, location, country = f.get("role"), f.get("location"), f.get("country")
    work_mode = f.get("work_mode")
    remote = work_mode == "remote" or info.remote_hint
    found: list[Finding] = []

    if f.get("not_a_job") or not (role or "").strip():
        return [Finding(R_X0, "I research hiring markets for one job role in one location. "
                              "Which role and location would you like me to research?",
                        "Stop here — I only research hiring markets")]
    if f.get("multiple_roles"):
        found.append(Finding(R_X1, "You mentioned more than one role or location. Which single role and "
                                   "location should I research?",
                             "Research the first role and location mentioned"))
    contradictions = [c for c in (f.get("contradictions") or []) if c and c.strip()]
    if contradictions:
        found.append(Finding(R_X2, _clip(f"These details conflict: {'; '.join(contradictions)}. Which is right?", 200),
                             "Ignore the conflicting details (all levels, any work mode)",
                             data={"contradictions": contradictions}))
    has_location = bool((location or "").strip()) and not info.remote_only
    if has_location and country is None and not info.options:
        if info.unsupported:
            nearest = [COUNTRY_NAMES[c] for c in (info.nearest or ["gb", "us", "in"])][:3]
            found.append(Finding(R_C1, _clip(f"The job source doesn't cover {info.unsupported}. Should I research "
                                             f"one of these markets instead: {', '.join(nearest)}?", 200),
                                 "End the run (market not covered)",
                                 options=nearest + ["End the run"], data={"unsupported": info.unsupported}))
        else:
            found.append(Finding(R_C1, _clip(f"Which country is '{location}' in?", 200),
                                 "End the run unless the country is a supported market"))
    if not has_location and not remote:
        found.append(Finding(R_L0, "Which city or country should I research?",
                             "End the run (no location given)"))
    if info.region_only and not (remote and country) and not suppress_l1:
        examples = tables().region_examples.get(info.region_key or "", [])
        area = location or ""
        tail = f" such as {', '.join(examples)}" if examples else ""
        found.append(Finding(R_L1, _clip(f"The whole of {area}, or a specific city{tail}?", 200),
                             _clip(f"Search all of {area}", 120), options=[f"All of {area}"] + examples))
    if info.options and country is None:
        city = (location or "").split(",")[0].strip()
        found.append(Finding(R_L2, _clip(f"Which {city} do you mean?", 200),
                             _clip(f"{city} taken as {info.options[0].label}", 120),
                             options=[c.label for c in info.options][:6],
                             data={"options": [(c.label, c.country, c.region) for c in info.options]}))
    if remote and country is None and (not (location or "").strip() or info.remote_only):
        found.append(Finding(R_L3, "Remote roles are still searched one country at a time. Which country "
                                   "should I search?", "End the run (no country given)",
                             options=["United Kingdom", "United States", "India", "Germany", "Canada", "Australia"]))
    umb = is_umbrella(role)
    if umb:
        found.append(Finding(R_T1, _clip(f"'{role}' covers many different jobs. Which kind do you mean?", 200),
                             _clip(f"Search '{role}' as written (all disciplines)", 120),
                             options=list(tables().umbrella[umb])[:6]))
    return found


# =============================================================================
# Questions
# =============================================================================
def build_questions(findings: list[Finding], llm_questions: list[ClarifyingQuestion] | None = None
                    ) -> list[ClarifyingQuestion]:
    """Rule templates first, then LLM questions; dedup, rank by severity, cut to 3, ids q1..q3."""
    items: list[tuple[int, str, str, list[str], str]] = []
    seen_codes: set[str] = set()
    seen_text: set[str] = set()
    for f in findings:
        if f.code in seen_codes:
            continue
        seen_codes.add(f.code)
        seen_text.add(norm_key(f.text))
        items.append((SEVERITY.index(f.code), f.code, f.text, f.options, f.default))
    for q in llm_questions or []:
        key = norm_key(q.text)
        if not key or key in seen_text:
            continue
        seen_text.add(key)
        items.append((SEVERITY.index(LLM_CODE), LLM_CODE, q.text, list(q.options), q.default_assumption))
    items.sort(key=lambda x: x[0])      # stable: rule order kept inside a severity
    out = []
    for i, (_, code, text, options, default) in enumerate(items[:MAX_QUESTIONS]):
        out.append(ClarifyingQuestion(id=f"q{i + 1}", text=_clip(text, 200), reason_code=code,  # type: ignore[arg-type]
                                      options=options[:6], default_assumption=_clip(default or "Proceed as written", 120)))
    return out


def _fallback_question() -> ClarifyingQuestion:
    return ClarifyingQuestion(id="q1", text="Which role and location should I research?", reason_code=R_X0,
                              default_assumption="Proceed with the request as written")


# =============================================================================
# LLM calls
# =============================================================================
def _backstop(state: ScoutState) -> tuple[ClarificationCheck | None, list[RunIssue], list[str]]:
    payload = {k: state.get(k) for k in ("role", "location", "seniority", "work_mode")}
    payload["country"] = COUNTRY_NAMES.get(state.get("country") or "", None)
    msgs = [SystemMessage(load_prompt("assess")),
            HumanMessage(f"<user_request>\n{data_tag(state.get('user_request') or '')}\n</user_request>\n"
                         f"<parsed_request>\n{data_tag(json.dumps(payload, ensure_ascii=False))}\n</parsed_request>")]
    try:
        res = call_structured(ClarificationCheck, msgs, node="assess", role="reasoning")
    except Exception as e:  # noqa: BLE001
        return None, [RunIssue(code="ASSESS_LLM_FAILED",
                               message=f"Ambiguity check ran on rules only ({type(e).__name__})")], []
    warns = [RunIssue(code="FALLBACK_MODEL_USED", message="assess_request: fallback model used")] \
        if res.fallback_used else []
    return res.value, warns, [res.model]


def _merge(state: ScoutState, asked: list[ClarifyingQuestion], answers: dict[str, str]
           ) -> tuple[ResolvedRequest | None, list[RunIssue], list[str]]:
    current = {k: state.get(k) for k in ("role", "location", "seniority", "work_mode")}
    qa = [{"question": q.text, "answer": answers[q.id]} for q in asked if q.id in answers]
    msgs = [SystemMessage(load_prompt("merge_answers")),
            HumanMessage(f"<original_request>\n{data_tag(state.get('user_request') or '')}\n</original_request>\n"
                         f"<current_fields>\n{data_tag(json.dumps(current, ensure_ascii=False))}\n</current_fields>\n"
                         f"<answers>\n{data_tag(json.dumps(qa, ensure_ascii=False))}\n</answers>")]
    try:
        res = call_structured(ResolvedRequest, msgs, node="assess", role="reasoning")
    except Exception as e:  # noqa: BLE001
        return None, [RunIssue(code="MERGE_FAILED",
                               message=f"Answers used as written; the AI merge failed ({type(e).__name__})")], []
    warns = [RunIssue(code="FALLBACK_MODEL_USED", message="assess_request merge: fallback model used")] \
        if res.fallback_used else []
    return res.value, warns, [res.model]


# =============================================================================
# Helpers
# =============================================================================
def _lower_cap(current: str | None, to: str) -> str:
    order = {"High": 2, "Medium": 1, "Low": 0}
    cur = current or "High"
    return to if order[to] < order[cur] else cur


def _fields(state: ScoutState) -> dict[str, Any]:
    keys = ("role", "location", "country", "country_resolution", "parent_region", "seniority", "work_mode",
            "not_a_job", "multiple_roles", "contradictions")
    return {k: state.get(k) for k in keys}


def _adopt_location(f: dict[str, Any], info: LocationInfo, resolution: str) -> None:
    """Fill country/parent_region from the alias resolution when the country is still open."""
    if f.get("country") is None and info.country:
        f["country"] = info.country
        f["country_resolution"] = resolution
        if info.parent_region:
            f["parent_region"] = info.parent_region


def _stop(code: str, message: str, status: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {"execution_status": status, "is_ambiguous": False, "clarifying_questions": [],
           "warnings": [RunIssue(code=code, message=message)]}
    out.update(extra or {})
    return out


# =============================================================================
# The node
# =============================================================================
def assess_request(state: ScoutState) -> dict:
    """N2: first pass (rules + backstop) or post-answer merge + bounded re-ask (§4.2 N2, FR-09/10)."""
    if state.get("execution_status") in ("failed", "cancelled", "stopped_not_a_job", "stopped_unsupported_market"):
        return {}
    if state.get("clarify_action") == "cancel":
        return {"execution_status": "cancelled", "is_ambiguous": False}
    if int(state.get("clarification_attempts") or 0) > 0:
        return _after_answers(state)
    return _first_pass(state)


def _first_pass(state: ScoutState) -> dict:
    existing = set(state.get("assumptions_made") or [])
    f = _fields(state)
    info = resolve_location(f["location"])
    assumptions: list[str] = []
    if f["country"] is None and info.country:
        _adopt_location(f, info, "alias")
        if info.assumption and info.assumption not in existing:
            assumptions.append(info.assumption)
    findings = evaluate_rules(f, info)
    warnings: list[RunIssue] = []
    models: list[str] = []
    llm_qs: list[ClarifyingQuestion] = []
    reasons = [x.code for x in findings]
    if not findings:
        check, warnings, models = _backstop(state)
        if check is not None and check.needs_clarification and check.reason.strip() and check.questions:
            reasons.append(f"{LLM_CODE}: {_clip(check.reason.strip(), 160)}")
            llm_qs = list(check.questions)
    is_amb = bool(findings or llm_qs)
    questions = build_questions(findings, llm_qs) if is_amb else []
    if is_amb and not questions:
        questions = [_fallback_question()]
        warnings.append(RunIssue(code="QUESTIONS_REBUILT", message="No usable question; a generic one was used"))
    out: dict[str, Any] = {
        "is_ambiguous": is_amb,
        "ambiguity_reasons": reasons,
        "clarifying_questions": questions,
        "pre_answer_role": state.get("role"),
        "pre_answer_location": state.get("location"),
        "assumptions_made": assumptions,
        "warnings": warnings,
        "models_used": models,
    }
    for k in ("country", "country_resolution", "parent_region"):
        if f.get(k) != state.get(k):
            out[k] = f[k]
    return out


def _apply_default(code: str, q: ClarifyingQuestion, f: dict[str, Any], contradictions: list[str]) -> None:
    """Field effects of an accepted default (other than the logged assumption)."""
    if code == R_X1:
        f["multiple_roles"] = False
    elif code == R_X2:
        text = " ".join(contradictions)
        if _WORKMODE_WORDS.search(text):
            f["work_mode"] = None
        if _SENIORITY_RE.search(text):
            f["seniority"] = None
        f["contradictions"] = []


def _verbatim(f: dict[str, Any], asked: dict[str, ClarifyingQuestion], answers: dict[str, str]) -> list[str]:
    """Merge-failure path: each answer used as written as the role/location qualifier."""
    notes = []
    for qid, ans in answers.items():
        code = asked[qid].reason_code
        if code in ROLE_CODES:
            role = f.get("role") or ""
            f["role"] = ans if norm_key(role) in norm_key(ans) else f"{ans} {role}".strip()
        elif code in LOCATION_CODES:
            f["location"] = ans
            f["country"] = None
            f["parent_region"] = None
        elif code in (R_X0, R_X1):
            r, loc = split_role_location(ans)
            f["role"] = r
            if loc:
                f["location"], f["country"], f["parent_region"] = loc, None, None
        notes.append(f"Answer used as written: '{_clip(ans, 80)}'")
    return notes


def _after_answers(state: ScoutState) -> dict:
    attempts = int(state.get("clarification_attempts") or 0)
    existing = set(state.get("assumptions_made") or [])
    asked_list: list[ClarifyingQuestion] = list(state.get("clarifying_questions") or [])
    asked = {q.id: q for q in asked_list}
    qas: list[QAPair] = [qa for qa in (state.get("questions_and_answers") or []) if qa.attempt == attempts]
    action = state.get("clarify_action") or "skip"
    answers: dict[str, str] = {}
    if action == "answer":
        for qa in qas:
            if qa.question_id in asked and qa.answered and qa.answer.strip() and not _VAGUE.match(qa.answer):
                answers[qa.question_id] = qa.answer.strip()
    defaulted = [q for q in asked_list if q.id not in answers]
    asked_codes = {q.reason_code for q in asked_list}
    answered_codes = {asked[qid].reason_code for qid in answers}
    defaulted_codes = {q.reason_code for q in defaulted}

    before = _fields(state)
    f = dict(before)
    contradictions = list(before.get("contradictions") or [])
    warnings: list[RunIssue] = []
    models: list[str] = []
    assumptions: list[str] = []
    resolution_from_answer = False

    # ---- merge the answers into fields (ResolvedRequest), else verbatim ----
    if answers:
        merged, warnings, models = _merge(state, asked_list, answers)
        if merged is not None:
            if "not_a_job" in merged.unresolved or not merged.role.strip():
                if before.get("not_a_job") or not (before.get("role") or "").strip():
                    return _stop("NOT_A_JOB", NOT_A_JOB_MESSAGE, "stopped_not_a_job",
                                 {"warnings": warnings + [RunIssue(code="NOT_A_JOB", message=NOT_A_JOB_MESSAGE)],
                                  "models_used": models})
            else:
                f["role"] = merged.role.strip()
            new_loc = (merged.location or "").strip() or None
            if new_loc and norm_key(new_loc) != norm_key(before.get("location")):
                f["location"], f["country"], f["parent_region"] = new_loc, None, None
                resolution_from_answer = True
            if merged.country in SUPPORTED_COUNTRIES and f.get("country") is None:
                f["_llm_country"] = merged.country
            if merged.parent_region:
                f["_llm_parent"] = merged.parent_region
            if merged.seniority:
                f["seniority"] = merged.seniority
            if merged.work_mode:
                f["work_mode"] = merged.work_mode
        else:
            assumptions += _verbatim(f, asked, answers)
            resolution_from_answer = True
    # Answering or defaulting a pause settles R-X0/R-X1/R-X2 flags.
    if before.get("not_a_job") or R_X0 in asked_codes:
        if not answers:
            return _stop("NOT_A_JOB", NOT_A_JOB_MESSAGE, "stopped_not_a_job")
        f["not_a_job"] = False
    if R_X1 in asked_codes:
        f["multiple_roles"] = False
    if R_X2 in asked_codes and R_X2 in answered_codes:
        f["contradictions"] = []

    # ---- country: alias map first, then the merge's allowlisted country ----
    llm_country = f.pop("_llm_country", None)
    llm_parent = f.pop("_llm_parent", None)
    info = resolve_location(f.get("location"))
    res_label = "answer" if resolution_from_answer or answered_codes & LOCATION_CODES else "alias"
    if f.get("country") is None:
        if info.country:
            _adopt_location(f, info, res_label)
            if info.assumption and info.assumption not in existing:
                assumptions.append(info.assumption)
        elif llm_country and not info.options and not info.unsupported:
            f["country"], f["country_resolution"] = llm_country, "answer"
            if f.get("location"):
                assumptions.append(f"{f['location']} taken as {COUNTRY_NAMES[llm_country]}")
        else:
            f["country_resolution"] = "unresolved"
    if f.get("country") and f.get("parent_region") is None and llm_parent and not info.region_only:
        f["parent_region"] = llm_parent

    # ---- re-check every rule on the new values ----
    findings = evaluate_rules(f, info, suppress_l1=bool(answered_codes & {R_C1, R_L0, R_L3}))
    pivot = (norm_key(f.get("role")) != norm_key(before.get("role"))
             or norm_key(f.get("location")) != norm_key(before.get("location")))
    role_changed = norm_key(f.get("role")) != norm_key(before.get("role"))
    loc_changed = norm_key(f.get("location")) != norm_key(before.get("location"))

    def _field_changed(code: str) -> bool:
        if code in ROLE_CODES:
            return role_changed
        if code in LOCATION_CODES:
            return loc_changed
        return role_changed or loc_changed

    blocking: list[Finding] = []
    for x in findings:
        if x.code in LOCATION_CRITICAL:
            blocking.append(x)
        elif pivot and not (x.code in defaulted_codes and not _field_changed(x.code)):
            blocking.append(x)

    # ---- defaults for the questions not answered (logged assumptions, cap Medium) ----
    cap = state.get("confidence_cap") or "High"
    blocking_codes = {x.code for x in blocking}
    for q in defaulted:
        if q.reason_code in LOCATION_CRITICAL or q.reason_code == R_X0:
            continue                      # re-asked, resolved below, or a clean stop
        if q.reason_code in blocking_codes and attempts < MAX_CLARIFY:
            continue                      # asked again (pivot)
        _apply_default(q.reason_code, q, f, contradictions)
        if q.default_assumption not in existing and q.default_assumption not in assumptions:
            assumptions.append(q.default_assumption)
        cap = _lower_cap(cap, "Medium")

    base: dict[str, Any] = {
        "role": f.get("role"), "location": f.get("location"), "country": f.get("country"),
        "country_resolution": f.get("country_resolution") or "unresolved",
        "parent_region": f.get("parent_region"), "seniority": f.get("seniority"),
        "work_mode": f.get("work_mode"), "not_a_job": bool(f.get("not_a_job")),
        "multiple_roles": bool(f.get("multiple_roles")), "contradictions": list(f.get("contradictions") or []),
        "pre_answer_role": before.get("role"), "pre_answer_location": before.get("location"),
        "models_used": models,
    }

    # ---- unsupported market declined -> clean stop (FR-10, A-32) ----
    c1 = next((x for x in blocking if x.code == R_C1), None)
    if c1 is not None and R_C1 in asked_codes and (c1.data.get("unsupported") or attempts >= MAX_CLARIFY):
        msg = _unsupported_message(c1.data.get("unsupported") or f.get("location"))
        return {**base, **_stop("UNSUPPORTED_MARKET", msg, "stopped_unsupported_market",
                                {"warnings": warnings + [RunIssue(code="UNSUPPORTED_MARKET", message=msg)],
                                 "assumptions_made": assumptions, "confidence_cap": cap})}

    if blocking and attempts < MAX_CLARIFY:
        questions = build_questions(blocking)
        return {**base, "is_ambiguous": True, "ambiguity_reasons": [x.code for x in blocking],
                "clarifying_questions": questions, "assumptions_made": assumptions,
                "confidence_cap": cap, "warnings": warnings}

    if blocking:                          # cap reached: no third pause (EC-06)
        warnings.append(RunIssue(code="CLARIFY_CAP_REACHED",
                                 message=f"Stopped asking after {MAX_CLARIFY} clarification pauses"))
        for x in blocking:
            if x.code == R_X0:
                return {**base, **_stop("NOT_A_JOB", NOT_A_JOB_MESSAGE, "stopped_not_a_job",
                                        {"warnings": warnings + [RunIssue(code="NOT_A_JOB", message=NOT_A_JOB_MESSAGE)]})}
            if x.code in (R_C1, R_L0, R_L3):
                msg = _unsupported_message(x.data.get("unsupported") or f.get("location"))
                return {**base, **_stop("UNSUPPORTED_MARKET", msg, "stopped_unsupported_market",
                                        {"warnings": warnings + [RunIssue(code="UNSUPPORTED_MARKET", message=msg)],
                                         "assumptions_made": assumptions, "confidence_cap": cap})}
        for x in blocking:
            if x.code == R_L2:
                label, code, region = x.data["options"][0]
                base.update(location=label, country=code, country_resolution="alias", parent_region=region)
            else:
                _apply_default(x.code, ClarifyingQuestion(id="q1", text=x.text, reason_code=x.code,
                                                          default_assumption=_clip(x.default, 120)), f, contradictions)
                base.update(seniority=f.get("seniority"), work_mode=f.get("work_mode"),
                            multiple_roles=bool(f.get("multiple_roles")),
                            contradictions=list(f.get("contradictions") or []))
            if x.default not in existing and x.default not in assumptions:
                assumptions.append(x.default)
            cap = _lower_cap(cap, "Medium")

    return {**base, "is_ambiguous": False, "ambiguity_reasons": [], "clarifying_questions": [],
            "assumptions_made": assumptions, "confidence_cap": cap, "warnings": warnings}

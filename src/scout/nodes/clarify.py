"""N3 `clarify`: interrupt #1 (PRD §4.2 N3, §4.4, FR-07).

Body order (R17): (1) build the payload purely, (2) validate it, (3) `interrupt()` with nothing
side-effecting before it, (4) validate the resume + nonce, (5) write the answers. The node re-runs
from its first line on resume, so steps 1-2 must be deterministic.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from scout.constants import MAX_CLARIFY, MAX_QUESTIONS
from scout.schemas import (
    ClarificationInterrupt,
    ClarificationResume,
    ClarifyingQuestion,
    QAPair,
    RequestEcho,
    RunIssue,
    make_nonce,
)
from scout.state import ScoutState

_FALLBACK_Q = ClarifyingQuestion(id="q1", text="Which role and location should I research?",
                                 reason_code="R-X0_NOT_A_JOB", default_assumption="Proceed with the request as written")


def build_payload(state: ScoutState) -> tuple[ClarificationInterrupt, list[RunIssue]]:
    """Pure: the interrupt payload from state (validated by the model constructor)."""
    attempts = int(state.get("clarification_attempts") or 0)
    thread_id = state.get("thread_id") or ""
    issues: list[RunIssue] = []
    questions = list(state.get("clarifying_questions") or [])
    if not questions:
        questions = [_FALLBACK_Q]
        issues.append(RunIssue(code="QUESTIONS_REBUILT", message="No clarifying question in state; a generic one was used"))
    elif len(questions) > MAX_QUESTIONS:
        questions = questions[:MAX_QUESTIONS]
        issues.append(RunIssue(code="QUESTIONS_TRUNCATED", message=f"Questions cut to {MAX_QUESTIONS}"))
    questions = [q.model_copy(update={"id": f"q{i + 1}"}) for i, q in enumerate(questions)]
    echo = RequestEcho(role=state.get("role"), location=state.get("location"), country=state.get("country"),
                       seniority=state.get("seniority"), work_mode=state.get("work_mode"),
                       requested_currency=state.get("requested_currency"), budget_note=state.get("budget_note"))
    payload = ClarificationInterrupt(thread_id=thread_id, nonce=make_nonce(thread_id, attempts),
                                     attempt=attempts + 1, request_echo=echo, questions=questions)
    return ClarificationInterrupt.model_validate(payload.model_dump()), issues


def _qa_pairs(questions: list[ClarifyingQuestion], action: str, answers: dict[str, str], attempt: int
              ) -> list[QAPair]:
    out = []
    for q in questions:
        ans = (answers.get(q.id) or "").strip() if action == "answer" else ""
        answered = bool(ans)
        out.append(QAPair(question=q.text, answer=ans, answered=answered,
                          default_applied=None if answered or action == "cancel" else q.default_assumption,
                          question_id=q.id, attempt=attempt))
    return out


def clarify(state: ScoutState) -> dict:
    """N3: pause with 1-3 questions; on resume record answers / skip / cancel."""
    attempts = int(state.get("clarification_attempts") or 0)
    if attempts >= MAX_CLARIFY:          # defensive: the router never sends a third pause
        return {"clarify_action": "skip",
                "warnings": [RunIssue(code="CLARIFY_CAP_REACHED", message="No third clarification pause")]}

    payload, issues = build_payload(state)                      # (1)+(2) pure
    resume: Any = interrupt(payload.model_dump())               # (3) nothing side-effecting above

    warnings = list(issues)
    try:                                                         # (4)
        r = ClarificationResume.model_validate(resume)
        if r.nonce != payload.nonce:
            raise ValueError("nonce mismatch")
        ids = {q.id for q in payload.questions}
        if not set(r.answers) <= ids:
            raise ValueError("answer for a question that wasn't asked")
        action, answers = r.action, dict(r.answers)
    except (ValidationError, ValueError, TypeError) as e:
        action, answers = "skip", {}
        reason = "nonce mismatch" if "nonce" in str(e) else type(e).__name__
        warnings.append(RunIssue(code="INVALID_RESUME",
                                 message=f"Invalid resume payload ({reason}); treated as skip, defaults applied"))

    out: dict[str, Any] = {                                      # (5)
        "questions_and_answers": _qa_pairs(payload.questions, action, answers, payload.attempt),
        "clarification_attempts": attempts + 1,
        "clarify_action": action,
        "warnings": warnings,
    }
    if action == "cancel":
        out["execution_status"] = "cancelled"
    return out

"""N0 `gate_request`: is this message a hiring-market request at all?

1. A cheap deterministic pre-check: a pure greeting ("hi", "thanks") is a greeting, no LLM call.
2. Otherwise the small model classifies it (`GateVerdict`, role "fast").
3. `hiring` / `unclear` continue to `intake` (unclear cases still get the R-X0 question there).
   `greeting` / `off_topic` stop the run with a short reply from the reasoning model (`GateReply`),
   or a fixed template if that call fails.

Fails open: any classifier error continues to `intake`, exactly as before this node existed.
The user's text is only ever sent inside `<user_request>` tags, as data.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from scout.constants import MAX_REQUEST_CHARS
from scout.llm import call_structured
from scout.nodes.intake import data_tag, normalise_text
from scout.progress import emit
from scout.prompts import load_prompt
from scout.schemas import GateReply, GateVerdict, RunIssue
from scout.state import ScoutState

log = logging.getLogger(__name__)

CONTINUE_KINDS = frozenset({"hiring", "unclear"})
STOP_KINDS = frozenset({"greeting", "off_topic"})
MAX_REPLY_CHARS = 500
NOT_A_JOB_WARNING = "Not a hiring-market request; Scout only researches one job role in one location."

_GREETING_WORDS = (
    "hi", "hii", "hiii", "hello", "hey", "heya", "hiya", "yo", "sup", "howdy", "greetings",
    "good morning", "good afternoon", "good evening", "morning", "evening",
    "thanks", "thank you", "thanks a lot", "thank you so much", "thx", "ty", "cheers",
    "ok", "okay", "cool", "bye", "goodbye", "how are you", "what's up", "whats up",
    "namaste", "hola",
)
_GREETING_RE = re.compile(
    r"^(?:(?:" + "|".join(re.escape(w) for w in sorted(_GREETING_WORDS, key=len, reverse=True)) + r")"
    r"(?:\s+(?:there|scout|team|all|everyone|again|so much))?[\s!.,?:)(]*)+$",
    re.IGNORECASE,
)


def is_pure_greeting(text: str | None) -> bool:
    """True for a message that is nothing but a greeting / thanks ("hi", "Hello there!", "thanks")."""
    if not text:
        return False
    t = normalise_text(text).strip()
    return bool(t) and len(t) <= 40 and bool(_GREETING_RE.match(t))


def fallback_reply(kind: str) -> str:
    hello = "Hi! " if kind == "greeting" else ""
    return (f"{hello}I only research hiring markets for one job role in one location, so I can't help "
            "with other requests. Try something like \"Data Analyst, Bangalore\" or \"Nurse, Manchester\".")


def _wrap(kind: str | None, text: str) -> list[Any]:
    head = f"Kind: {kind}\n" if kind else ""
    return [HumanMessage(f"{head}<user_request>\n{data_tag(text)}\n</user_request>")]


def classify(text: str) -> tuple[str | None, str, list[str]]:
    """(kind, reason, models). kind None = the classifier failed (fail open)."""
    if is_pure_greeting(text):
        return "greeting", "pure greeting (pre-check)", []
    msgs = [SystemMessage(load_prompt("gate")), *_wrap(None, text)]
    try:
        res = call_structured(GateVerdict, msgs, node="gate_request", role="fast")
    except Exception as e:  # noqa: BLE001 - StructuredOutputFailed, LLMUnavailable, anything: fail open
        log.warning("gate_request classifier failed (%s); continuing to intake", type(e).__name__)
        return None, "", []
    return res.value.kind, res.value.reason, [res.model]


def write_reply(kind: str, text: str) -> tuple[str, list[str]]:
    """The reasoning model's short reply; the fixed template if it fails or is empty / too long."""
    msgs = [SystemMessage(load_prompt("gate_reply")), *_wrap(kind, text)]
    try:
        res = call_structured(GateReply, msgs, node="gate_request", role="reasoning")
    except Exception as e:  # noqa: BLE001
        log.warning("gate_request reply failed (%s); using the template", type(e).__name__)
        return fallback_reply(kind), []
    reply = (res.value.reply or "").strip()
    if not reply or len(reply) > MAX_REPLY_CHARS:
        return fallback_reply(kind), [res.model]
    return reply, [res.model]


def gate_request(state: ScoutState, config: RunnableConfig = None) -> dict:  # type: ignore[assignment]
    """START -> gate_request -> intake | END."""
    raw = state.get("user_request")
    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        # Structured fields only (role/location given) or an empty request: intake handles both.
        return {"gate_kind": "hiring" if (state.get("role") or "").strip() else None}
    emit("gate_request", message="Checking the request")
    text = text[:MAX_REQUEST_CHARS]

    kind, reason, models = classify(text)
    if kind not in STOP_KINDS:
        out: dict[str, Any] = {"gate_kind": kind}
        if state.get("assistant_reply"):
            out["assistant_reply"] = ""      # a reused thread: drop an earlier run's reply
        if models:
            out["models_used"] = models
        return out

    reply, reply_models = write_reply(kind, text)
    cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    out = {
        "gate_kind": kind,
        "assistant_reply": reply,
        "execution_status": "stopped_not_a_job",
        "warnings": [RunIssue(code="NOT_A_JOB", message=NOT_A_JOB_WARNING)],
        "models_used": models + reply_models,
    }
    tid = cfg.get("thread_id")
    if tid:
        out["thread_id"] = str(tid)
    log.info("gate_request stopped the run: %s (%s)", kind, reason)
    return out

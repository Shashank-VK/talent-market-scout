"""N1 `intake`: input guard, budget split, location resolution and the `IntakeParse` call (PRD §4.2 N1).

Precedence (§4.9): explicit in this request > clarification answer (assess) > stored > default.
The location resolver here is shared with `assess_request` (R-C1, R-L1, R-L2, R-L3).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from scout.config import countries
from scout.constants import API_CALL_BUDGET, COUNTRY_NAMES, MAX_REQUEST_CHARS, SUPPORTED_COUNTRIES
from scout.llm import call_structured
from scout.prompts import load_prompt
from scout.schemas import IntakeParse, RunIssue
from scout.state import ScoutState

log = logging.getLogger(__name__)

EMPTY_MESSAGE = "Please give a role and a location, e.g. 'Data Analyst, Bangalore'."
STORE_KEY = "scout"


# =============================================================================
# Text helpers
# =============================================================================
def validate_request(text: str) -> str:
    """CLI/API guard (FR-01, EC-46): empty -> ValueError; longer than MAX_REQUEST_CHARS -> cut."""
    if text is None or not str(text).strip():
        raise ValueError(EMPTY_MESSAGE)
    t = str(text).strip()
    return t[:MAX_REQUEST_CHARS]


def normalise_text(text: str) -> str:
    """NFKC + collapse whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def norm_key(text: str | None) -> str:
    """Lookup key: NFKC, accent-folded, lower case, single spaces, no trailing dots/punctuation."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    t = re.sub(r"\s+", " ", t).strip(" .;:!?-()[]\"'")
    return t


def data_tag(text: str) -> str:
    """Neutralise angle brackets so user text cannot close the XML data tag it sits in."""
    return text.replace("<", "‹").replace(">", "›")


# ---- Budget (FR-03, S2) --------------------------------------------------------
_NUM = r"\d[\d,]*(?:\.\d+)?"
_PERIOD = r"(?:\s*(?:/|per|a)\s*(?:year|yr|annum|month|mo|hour|hr|day|week))?"
_BUDGET = re.compile(
    rf"""(?ix)
    (?:\b(?:budget|salary|ctc|pay|package|up\s*to|upto)\b\s*(?:of|is|:|around|~)?\s*)?
    (?P<note>
        [$€£₹]\s?{_NUM}\s*(?:k|m|mn|lpa|lakhs?|cr|crores?)?\b
            (?:\s*(?:-|–|to)\s*[$€£₹]?\s?{_NUM}\s*(?:k|m|mn|lpa|lakhs?)?\b)?{_PERIOD}
      | \b{_NUM}\s*(?:(?:-|–|to)\s*{_NUM}\s*)?(?:lpa|lakhs?(?:\s+per\s+annum)?|crores?|cr|k)\b{_PERIOD}
      | \b{_NUM}\s*(?:usd|inr|gbp|eur|aud|cad|sgd|chf|nzd|zar)\b{_PERIOD}
    )
    """
)


def split_budget(text: str) -> tuple[str, str | None]:
    """Remove budget text from the request; return (text_without_budget, budget_note)."""
    notes: list[str] = []

    def _take(m: re.Match[str]) -> str:
        notes.append(m.group("note").strip())
        return " "

    out = _BUDGET.sub(_take, text)
    out = re.sub(r"\s+,", ",", re.sub(r"\s+", " ", out)).strip(" ,")
    return out, ("; ".join(notes) if notes else None)


# ---- Fallback split (N1 failure path) --------------------------------------------
def split_role_location(text: str) -> tuple[str, str | None]:
    """Last-comma split, then ' in ' split; else (text, None)."""
    t = text.strip()
    if "," in t:
        role, loc = t.rsplit(",", 1)
        if role.strip() and loc.strip():
            return role.strip(), loc.strip()
    m = re.match(r"(?is)^(.+?)\s+(?:in|at|near|based in)\s+(.+)$", t)
    if m and m.group(1).strip() and m.group(2).strip():
        return m.group(1).strip(), m.group(2).strip()
    return t, None


_CURRENCY_PHRASE = re.compile(r"\s*\b(?:in|currency:?)\s+([A-Z]{3})\b\s*$")


# =============================================================================
# Location resolution (alias map first; shared with assess_request)
# =============================================================================
@dataclass
class Candidate:
    label: str
    country: str
    region: str | None = None
    keys: list[str] = field(default_factory=list)


@dataclass
class LocationInfo:
    raw: str | None
    country: str | None = None            # supported code resolved from the tables
    parent_region: str | None = None
    region_only: bool = False             # R-L1
    region_key: str | None = None
    remote_hint: bool = False             # the location text said remote/anywhere
    remote_only: bool = False             # nothing but remote/anywhere (R-L3 when no country)
    collision: str | None = None          # collision city key
    options: list[Candidate] = field(default_factory=list)  # >= 2 supported candidates left (R-L2)
    assumption: str | None = None
    unsupported: str | None = None        # name of a known unsupported market (R-C1)
    nearest: list[str] = field(default_factory=list)

    @property
    def known(self) -> bool:
        return bool(self.country or self.options or self.unsupported)


@dataclass
class _Tables:
    aliases: dict[str, str]
    parent: dict[str, str]
    regions: dict[str, str]
    qualifiers: dict[str, str]
    region_examples: dict[str, list[str]]
    collisions: dict[str, tuple[list[Candidate], str | None]]
    unsupported: dict[str, tuple[str, str, list[str]]]   # key -> (code, name, nearest)
    umbrella: dict[str, list[str]]
    currencies: frozenset[str]


@lru_cache(maxsize=1)
def tables() -> _Tables:
    """Load config/countries.toml once, with every key normalised."""
    c = countries()
    supported = set(SUPPORTED_COUNTRIES)
    aliases = {norm_key(k): v for k, v in c.get("aliases", {}).items() if v in supported}
    regions: dict[str, str] = {}
    for code, names in c.get("regions", {}).items():
        for n in names:
            regions[norm_key(n)] = code
    for code, name in c.get("countries", {}).items():
        regions.setdefault(norm_key(name), code)
    collisions: dict[str, tuple[list[Candidate], str | None]] = {}
    for key, spec in c.get("collisions", {}).items():
        cands = [Candidate(label=x["label"], country=x["country"], region=x.get("region"),
                           keys=[norm_key(k) for k in x.get("keys", [])]) for x in spec.get("candidates", [])]
        collisions[norm_key(key)] = (cands, spec.get("dominant"))
    unsupported: dict[str, tuple[str, str, list[str]]] = {}
    for code, spec in c.get("unsupported", {}).items():
        for n in spec.get("names", []):
            unsupported[norm_key(n)] = (code, spec.get("name", code.upper()),
                                        [x for x in spec.get("nearest", []) if x in supported])
    return _Tables(
        aliases=aliases,
        parent={norm_key(k): v for k, v in c.get("parent_region", {}).items()},
        regions=regions,
        qualifiers={norm_key(k): v for k, v in c.get("qualifiers", {}).items()},
        region_examples={norm_key(k): v for k, v in c.get("region_examples", {}).items()},
        collisions=collisions,
        unsupported=unsupported,
        umbrella={norm_key(k): v for k, v in c.get("umbrella", {}).items()},
        currencies=frozenset(c.get("currencies", {}).get("iso", [])),
    )


_REMOTE = re.compile(r"(?i)\b(?:fully\s+)?(?:remote(?:ly)?|anywhere(?:\s+in)?|worldwide|globally|global|"
                     r"work\s+from\s+home|wfh)\b")


def _qualifier_country(part: str) -> str | None:
    t = tables()
    return t.aliases.get(part) or t.regions.get(part) or t.qualifiers.get(part)


def _title(text: str) -> str:
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in text.split())


def resolve_location(location: str | None, preferred_country: str | None = None) -> LocationInfo:
    """Alias-map resolution of a free-text location (N1, R-L1/R-L2/R-C1 inputs).

    `preferred_country` (a stored default, §4.9) only picks between collision candidates.
    """
    info = LocationInfo(raw=location)
    if not location or not location.strip():
        return info
    t = tables()
    text = location
    if _REMOTE.search(text):
        info.remote_hint = True
        text = _REMOTE.sub(" ", text)
    parts = [norm_key(p) for p in re.split(r"[,/]| - ", text)]
    parts = [p for p in parts if p]
    if not parts:
        info.remote_only = True
        return info
    head, quals = parts[0], parts[1:]
    if not quals and " " in head and head not in t.aliases and head not in t.regions \
            and head not in t.collisions and head not in t.unsupported:
        # "Austin TX", "Cambridge UK": try a trailing qualifier word
        first, last = head.rsplit(" ", 1)
        if _qualifier_country(last) or last in t.unsupported:
            head, quals = first, [last]
    qual_country = next((_qualifier_country(q) for q in reversed(quals) if _qualifier_country(q)), None)
    qual_unsupported = next((t.unsupported[q] for q in reversed(quals) if q in t.unsupported), None)

    if head in t.collisions:
        cands, dominant = t.collisions[head]
        info.collision = head
        picked = [c for c in cands if any(q in c.keys for q in quals)]
        if not picked and qual_country:
            picked = [c for c in cands if c.country == qual_country]
        if not picked and qual_country:      # qualifier names a country with no candidate: trust it
            info.country = qual_country
            return info
        pool = picked or cands
        supported = [c for c in pool if c.country in SUPPORTED_COUNTRIES]
        dropped = [c for c in pool if c.country not in SUPPORTED_COUNTRIES]
        if not supported:
            first = dropped[0] if dropped else None
            if first is not None:
                info.unsupported = first.label
            return info
        if len(supported) > 1 and preferred_country:
            pref = [c for c in supported if c.country == preferred_country]
            if pref:
                supported = pref
        if len(supported) == 1:
            c = supported[0]
            info.country, info.parent_region = c.country, c.region
            if not picked and dropped:
                names = ", ".join(d.label for d in dropped)
                info.assumption = (f"{_title(head)} taken as {c.label}; "
                                   f"{names} isn't covered by the job source")
            elif not picked and len(pool) > 1:
                info.assumption = f"{_title(head)} taken as {c.label} (your stored default country)"
            return info
        if dominant and not picked:
            c = next((x for x in supported if x.country == dominant), supported[0])
            others = ", ".join(x.label for x in supported if x is not c)
            info.country, info.parent_region = c.country, c.region
            info.assumption = f"{_title(head)} taken as {c.label} (not {others})"
            return info
        info.options = supported
        return info

    if head in t.aliases:
        info.country = t.aliases[head]
        info.parent_region = t.parent.get(head)
        return info
    if head in t.regions:
        info.country = t.regions[head]
        info.region_only = True
        info.region_key = head
        return info
    if head in t.unsupported or qual_unsupported:
        code, name, nearest = t.unsupported.get(head) or qual_unsupported  # type: ignore[misc]
        info.unsupported, info.nearest = name, nearest
        return info
    if qual_country:
        info.country = qual_country
        q = next((q for q in reversed(quals) if q in t.regions and t.regions[q] == qual_country), None)
        if q and q not in {norm_key(n) for n in COUNTRY_NAMES.values()} and len(q) > 3:
            info.parent_region = _title(q)
        return info
    return info


def valid_currency(code: str | None) -> bool:
    return bool(code) and code.upper() in tables().currencies  # type: ignore[union-attr]


# =============================================================================
# Store (stretch, §4.9)
# =============================================================================
def read_preferences(store: Any, user_id: str) -> dict[str, Any]:
    """`store.get(("users", user_id, "preferences"), "scout")` -> value dict, or {} (never raises)."""
    if store is None:
        return {}
    try:
        item = store.get(("users", user_id, "preferences"), STORE_KEY)
    except Exception as e:  # noqa: BLE001
        log.warning("store read failed: %s", type(e).__name__)
        return {}
    value = getattr(item, "value", item) if item is not None else None
    return dict(value) if isinstance(value, dict) else {}


# =============================================================================
# LLM parse
# =============================================================================
def _parse_with_llm(text: str) -> tuple[IntakeParse | None, list[RunIssue], list[str]]:
    """IntakeParse through call_structured; only the request text is sent (contributor-tier rule)."""
    msgs = [SystemMessage(load_prompt("intake")),
            HumanMessage(f"<user_request>\n{data_tag(text)}\n</user_request>")]
    try:
        res = call_structured(IntakeParse, msgs, node="intake", role="reasoning")
    except Exception as e:  # noqa: BLE001 - StructuredOutputFailed, LLMUnavailable, ...
        return None, [RunIssue(code="INTAKE_PARSE_FAILED",
                               message=f"Request parsed without the AI model ({type(e).__name__}); "
                                       "used a simple 'role, location' split")], []
    warns = []
    if res.fallback_used:
        warns.append(RunIssue(code="FALLBACK_MODEL_USED", message="intake: fallback model used"))
    return res.value, warns, [res.model]


# =============================================================================
# The node
# =============================================================================
def intake(state: ScoutState, config: RunnableConfig, *, store=None) -> dict:  # noqa: ANN001 - unannotated so LangGraph injects the store
    """N1: guard -> normalise -> budget split -> IntakeParse -> alias map -> precedence (§4.2, §4.9)."""
    cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = str(cfg.get("thread_id") or state.get("thread_id") or "")
    user_id = state.get("user_id") or "local"
    out: dict[str, Any] = {"thread_id": thread_id, "user_id": user_id}
    if not state.get("run_timestamp"):
        out["run_timestamp"] = datetime.now(timezone.utc)

    warnings: list[RunIssue] = []
    assumptions: list[str] = []
    explicit_role = (state.get("role") or "").strip() or None
    explicit_loc = (state.get("location") or "").strip() or None
    raw = state.get("user_request")
    raw = raw if isinstance(raw, str) and raw.strip() else None

    # ---- input guard (before any LLM call) ----
    if raw is None and explicit_role is None:
        out.update(execution_status="failed",
                   errors=[RunIssue(code="EMPTY_REQUEST", message=EMPTY_MESSAGE)])
        return out
    if raw is None:
        raw = f"{explicit_role}, {explicit_loc}" if explicit_loc else explicit_role
    if len(raw) > MAX_REQUEST_CHARS:
        raw = raw[:MAX_REQUEST_CHARS]
        warnings.append(RunIssue(code="INPUT_TRUNCATED",
                                 message=f"Request shortened to {MAX_REQUEST_CHARS} characters"))
    text = normalise_text(raw)
    stripped, budget_note = split_budget(text)

    # ---- LLM parse (free text, or fields: still fills parent_region / contradictions) ----
    parsed, parse_warns, models = _parse_with_llm(stripped or text)
    warnings += parse_warns

    regex_currency: str | None = None
    if parsed is None:
        body = stripped
        m = _CURRENCY_PHRASE.search(body)
        if m and norm_key(m.group(1)) not in tables().aliases:
            regex_currency, body = m.group(1), body[: m.start()].strip()
        f_role, f_loc = split_role_location(body) if body else (text, None)
        parsed = IntakeParse(role=f_role or text, location=f_loc)

    # ---- explicit fields win over the parse ----
    role = explicit_role or (parsed.role or "").strip() or None
    if role:
        role, role_budget = split_budget(role)
        budget_note = budget_note or role_budget
        role = role or None
    location = explicit_loc or ((parsed.location or "").strip() or None)
    seniority = state.get("seniority") or parsed.seniority
    work_mode = state.get("work_mode") or parsed.work_mode

    # ---- currency (explicit > stored > local default) ----
    prefs = read_preferences(store, user_id)
    preferences_applied: dict[str, str] = {}
    currency_in = state.get("requested_currency") or parsed.currency or regex_currency
    requested_currency: str | None = None
    if currency_in:
        if valid_currency(currency_in):
            requested_currency = currency_in.upper()
        else:
            warnings.append(RunIssue(code="INVALID_CURRENCY",
                                     message=f"'{str(currency_in)[:10]}' is not an ISO 4217 currency code; ignored"))
    if requested_currency is None and valid_currency(prefs.get("preferred_currency")):
        requested_currency = str(prefs["preferred_currency"]).upper()
        preferences_applied["requested_currency"] = "stored"

    # ---- country: explicit > alias map > LLM (allowlisted) > stored default ----
    stored_country = prefs.get("default_country") if prefs.get("default_country") in SUPPORTED_COUNTRIES else None
    info = resolve_location(location, preferred_country=stored_country)
    if info.remote_hint and work_mode is None:
        work_mode = "remote"
    country: str | None = None
    resolution = "unresolved"
    parent_region = info.parent_region
    explicit_country = state.get("country")
    if explicit_country in SUPPORTED_COUNTRIES:
        country, resolution = explicit_country, "explicit"
    elif info.country:
        country, resolution = info.country, "alias"
        if info.assumption:
            assumptions.append(info.assumption)
            if stored_country and "stored default" in info.assumption:
                resolution = "stored_default"
                preferences_applied["country"] = "stored"
    elif info.options or info.unsupported:
        pass                                # assess_request asks (R-L2 / R-C1)
    elif parsed.country in SUPPORTED_COUNTRIES and (location or work_mode == "remote"):
        country, resolution = parsed.country, "llm_inferred"
        where = location or "The remote search"
        assumptions.append(f"{where} taken as {COUNTRY_NAMES[parsed.country]}")
    elif stored_country and (location is None or info.remote_only):
        country, resolution = stored_country, "stored_default"
        preferences_applied["country"] = "stored"
        assumptions.append(f"Country taken from your stored default: {COUNTRY_NAMES[stored_country]}")
    if parent_region is None and country and parsed.country == country and parsed.parent_region \
            and not info.region_only:
        parent_region = parsed.parent_region

    out.update(
        user_request=text,
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,
        requested_currency=requested_currency,
        country=country,
        country_resolution=resolution,
        parent_region=parent_region,
        budget_note=budget_note,
        preferences_applied=preferences_applied,
        contradictions=list(parsed.contradictions or []),
        multiple_roles=bool(parsed.multiple_roles),
        not_a_job=bool(parsed.not_a_job),
        api_call_budget=API_CALL_BUDGET,
        search_attempt=1,
        broaden_attempts=0,
        fetch_turns_this_pass=0,
        clarification_attempts=0,
        confidence_cap="High",
        execution_status="running",
        assumptions_made=assumptions,
        warnings=warnings,
        models_used=models,
    )
    return out


def request_summary(state: ScoutState) -> str:
    """Compact JSON of the request fields (no personal data) for LLM prompts."""
    keys = ("role", "location", "seniority", "work_mode")
    return json.dumps({k: state.get(k) for k in keys}, ensure_ascii=False)

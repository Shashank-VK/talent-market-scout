"""Deduplication of raw postings (PRD §4.6A).

Exact normalised keys only (no fuzzy matching). `dedupe` recomputes from the whole of
`raw_postings` (append-only, fetch order) on every pass, so it is idempotent; there is no cap
and no area filter (revision 2 B4, revision 3 K3).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

from scout.schemas import Posting

LEGAL_SUFFIXES: frozenset[str] = frozenset({
    "pvt", "private", "ltd", "limited", "inc", "llc", "llp", "gmbh", "plc", "corp", "corporation", "co",
})
UNDISCLOSED_NAMES: frozenset[str] = frozenset({
    "", "confidential", "undisclosed", "not disclosed", "company confidential", "confidential company",
})

_APOSTROPHES = re.compile(r"['’‘`]")
_NON_WORD = re.compile(r"[^\w\s+#]|_")
_SPACES = re.compile(r"\s+")
_BRACKETS = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_TITLE_NOISE = re.compile(
    r"\b(?:urgent(?:ly)?(?:\s+(?:hiring|requirement|opening))?|immediate\s+join(?:er|ers|ing)"
    r"|immediate\s+start)\b",
    re.I,
)
_REQ_CODE = re.compile(
    r"(?:\b(?:req(?:uisition)?|job\s*id|job\s*code|ref|jr|id)\b\s*(?:no\.?|number)?\s*[:#-]?\s*"
    r"[a-z0-9-]*\d[a-z0-9-]*)|(?:#\s*\d+)|(?:\b[a-z]{0,3}-?\d{4,}\b)",
    re.I,
)


def norm_text(s: str | None) -> str:
    """NFKC -> casefold -> strip punctuation except `+#` -> collapse whitespace (§4.6A norm())."""
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", s).casefold()
    t = _APOSTROPHES.sub("", t)
    t = _NON_WORD.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def norm_company(s: str | None) -> str:
    """norm_text plus trailing legal suffixes dropped (pvt, ltd, inc, gmbh, ...)."""
    tokens = norm_text(s).split()
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def is_undisclosed(company: str | None) -> bool:
    """True when the employer name is missing or a placeholder like "Confidential"."""
    return norm_company(company) in UNDISCLOSED_NAMES


def norm_title(s: str | None) -> str:
    """norm_text after dropping bracketed tags `(m/f/d)`, "urgent", "immediate joiner", requisition codes."""
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", s)
    t = _BRACKETS.sub(" ", t)
    t = _TITLE_NOISE.sub(" ", t)
    t = _REQ_CODE.sub(" ", t)
    return norm_text(t)


def _city(p: Posting) -> str:
    if p.location_area:
        return p.location_area[-1]
    return p.location_display.split(",")[0] if p.location_display else ""


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def secondary_key(p: Posting) -> str:
    """sha1(company|title|city); undisclosed company adds sha1(snippet[:120])."""
    undisclosed = is_undisclosed(p.company)
    company = "" if undisclosed else norm_company(p.company)
    base = f"{company}|{norm_title(p.title)}|{norm_text(_city(p))}"
    if undisclosed:
        base += "|" + _sha1(p.snippet[:120])
    return _sha1(base)


def multi_location_key(p: Posting) -> str | None:
    """sha1(company|title|snippet[:200]) ignoring the city; only for a named company and a non-empty snippet."""
    snip = norm_text(p.snippet[:200])
    if is_undisclosed(p.company) or not snip:
        return None
    return _sha1(f"{norm_company(p.company)}|{norm_title(p.title)}|{snip}")


@dataclass
class DedupeResult:
    unique: dict[str, Posting] = field(default_factory=dict)
    duplicates_removed: int = 0
    missing_id_removed: int = 0
    multi_location_merged: int = 0


def _has_struct_salary(p: Posting) -> bool:
    return (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted


def _has_salary(p: Posting) -> bool:
    return _has_struct_salary(p) or bool(p.pay_text)


def _fill(kept: Posting, donor: Posting) -> Posting:
    """A later copy fills only a missing salary and a missing `created` (§4.6A "which copy is kept")."""
    upd: dict[str, object] = {}
    if not _has_salary(kept) and _has_salary(donor):
        if _has_struct_salary(donor):
            upd.update(salary_min=donor.salary_min, salary_max=donor.salary_max,
                       salary_currency=donor.salary_currency, salary_period=donor.salary_period,
                       salary_is_predicted=False)
        if not kept.pay_text and donor.pay_text:
            upd["pay_text"] = donor.pay_text
        upd["salary_snippet"] = donor.pay_text or donor.snippet or None
    if kept.created is None and donor.created is not None:
        upd.update(created=donor.created, created_raw=donor.created_raw)
    return kept.model_copy(update=upd) if upd else kept


def dedupe(raw: list[Posting]) -> DedupeResult:
    """Primary id -> secondary key -> multi-location key; first seen kept (§4.6A)."""
    res = DedupeResult()
    id_to_kept: dict[str, str] = {}
    sec_to_kept: dict[str, str] = {}
    ml_to_kept: dict[str, str] = {}
    for p in raw:
        pid = (p.id or "").strip()
        if not pid:
            res.missing_id_removed += 1
            continue
        if pid in id_to_kept:
            kid = id_to_kept[pid]
            res.unique[kid] = _fill(res.unique[kid], p)
            res.duplicates_removed += 1
            continue
        sk = secondary_key(p)
        if sk in sec_to_kept:
            kid = sec_to_kept[sk]
            id_to_kept[pid] = kid
            res.unique[kid] = _fill(res.unique[kid], p)
            res.duplicates_removed += 1
            continue
        mk = multi_location_key(p)
        if mk is not None and mk in ml_to_kept:
            kid = ml_to_kept[mk]
            id_to_kept[pid] = kid
            sec_to_kept.setdefault(sk, kid)
            res.unique[kid] = _fill(res.unique[kid], p)
            res.multi_location_merged += 1
            continue
        kept = p if p.id == pid else p.model_copy(update={"id": pid})
        res.unique[pid] = kept
        id_to_kept[pid] = pid
        sec_to_kept[sk] = pid
        if mk is not None:
            ml_to_kept[mk] = pid
    return res

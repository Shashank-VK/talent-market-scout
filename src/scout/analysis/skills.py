"""Skill canonicalisation and counting (PRD §4.6C, R10, R11, ISS-13)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache

from scout.config import skill_aliases
from scout.constants import (
    JD_SKILL_MIN_COUNT,
    JD_SKILL_SMALL_SCOPE,
    JD_SKILLS_N,
    MAX_EVIDENCE_IDS,
    SENIORITY_MIN_N,
    TOP_SKILLS_N,
)
from scout.schemas import Posting, PostingLabel, SkillCount, SkillStats

_PUNCT = re.compile(r"[^\w\s+#.]")
_SPACES = re.compile(r"\s+")


def _norm(raw: str) -> str:
    """§4.6C step 2: NFKC -> casefold -> strip punctuation except `+#.` -> trim."""
    s = unicodedata.normalize("NFKC", raw).casefold()
    s = _PUNCT.sub(" ", s).replace("_", " ")
    s = _SPACES.sub(" ", s).strip()
    return s.strip(".").strip() if not s.startswith(".") else s.rstrip(".").strip()


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    """Normalised alias (with and without spaces) -> canonical display name."""
    index: dict[str, str] = {}
    table: dict[str, list[str]] = skill_aliases().get("aliases", {})
    for canonical, aliases in table.items():
        for alias in [canonical, *aliases]:
            key = _norm(alias)
            if key:
                index.setdefault(key, canonical)
                index.setdefault(key.replace(" ", ""), canonical)
    return index


def canonical_skill_names() -> list[str]:
    """The canonical names, listed in the screening prompt so batches agree (ISS-13)."""
    return sorted(skill_aliases().get("aliases", {}).keys(), key=str.casefold)


def canonical_skill(raw: str) -> str:
    """Map a raw skill string to its canonical name; unknown -> title-cased normalised string."""
    key = _norm(raw)
    if not key:
        return ""
    index = _alias_index()
    hit = index.get(key) or index.get(key.replace(" ", ""))
    if hit:
        return hit
    return " ".join(w[:1].upper() + w[1:] for w in key.split(" "))


def _employer_key(company: str | None) -> str:
    return _SPACES.sub(" ", (company or "").casefold()).strip()


def compute_skills(relevant: list[Posting], labels: dict[str, PostingLabel],
                   seniority: str | None) -> SkillStats:
    """§4.6C steps 1-9. Scope = R_s ∩ R_t if |R_s| >= SENIORITY_MIN_N, else R_t (R11)."""
    seen: set[str] = set()
    unique: list[Posting] = []
    for p in relevant:                      # step 4: a posting can't count twice
        if p.id not in seen:
            seen.add(p.id)
            unique.append(p)

    r_t = [p for p in unique if p.snippet.strip()]
    fallback = False
    scope = r_t
    if seniority:
        r_s = [p for p in unique if p.id in labels and labels[p.id].seniority == seniority]
        if len(r_s) >= SENIORITY_MIN_N:
            r_s_ids = {p.id for p in r_s}
            scope = [p for p in r_t if p.id in r_s_ids]
        else:
            fallback = True

    per_posting: dict[str, set[str]] = {}
    counts: Counter[str] = Counter()
    for p in scope:
        label = labels.get(p.id)
        names = {c for c in (canonical_skill(s) for s in (label.skills if label else [])) if c}
        per_posting[p.id] = names           # step 3: once per posting
        counts.update(names)

    n = len(scope)
    employers = {k for k in (_employer_key(p.company) for p in scope) if k}
    if n == 0 or not counts:
        return SkillStats(scope_n=n, insufficient=True, seniority_fallback=fallback,
                          distinct_employers_in_scope=len(employers))

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].casefold()))  # step 7
    top = [SkillCount(name=k, count=c, share=round(100 * c / n, 1)) for k, c in ranked[:TOP_SKILLS_N]]
    min_count = JD_SKILL_MIN_COUNT if n >= JD_SKILL_SMALL_SCOPE else JD_SKILL_MIN_COUNT - 1
    jd = [k for k, c in ranked if c >= min_count][:JD_SKILLS_N]  # step 8

    focus = set(jd or [t.name for t in top[:JD_SKILLS_N]])
    evidence = [p.id for p in scope if per_posting[p.id] & focus][:MAX_EVIDENCE_IDS]
    return SkillStats(scope_n=n, top=top, top_skills_for_jd=jd, insufficient=False,
                      seniority_fallback=fallback, distinct_employers_in_scope=len(employers),
                      evidence_ids=evidence)

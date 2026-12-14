"""Demand metric 3: top hiring employers, agency and undisclosed shares (PRD §4.6D, R12, ISS-16)."""

from __future__ import annotations

from collections import Counter, defaultdict

from scout.analysis.dedupe import is_undisclosed, norm_company
from scout.config import known_agencies
from scout.constants import AGENCY_FLAG_SHARE, MAX_EVIDENCE_IDS, TOP_EMPLOYERS_N
from scout.schemas import EmployerCount, EmployerStats, Posting, PostingLabel

# Words a staffing firm may add to its listed name and still be the same firm ("Randstad India").
GENERIC_SUFFIX_WORDS: frozenset[str] = frozenset({
    "india", "uk", "us", "usa", "america", "north", "global", "group", "services", "service", "staffing",
    "recruitment", "recruiting", "consulting", "consultants", "solutions", "technologies", "technology",
    "international", "specialist", "it", "professional", "professionals", "rpo", "talent", "workforce",
    "pte", "pty", "sa", "ag", "bv", "nv", "the",
})


def _agency_keys() -> tuple[tuple[str, ...], ...]:
    names = known_agencies().get("agencies", [])
    return tuple(tuple(norm_company(n).split()) for n in names if norm_company(n))


def is_known_agency(company: str | None) -> bool:
    """On known_agencies.toml: exact normalised match, or the listed name + only generic words."""
    tokens = norm_company(company).split()
    for key in _agency_keys():
        if tokens[:len(key)] == list(key) and all(t in GENERIC_SUFFIX_WORDS for t in tokens[len(key):]):
            return True
    return False


def _pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else 0.0


def compute_employers(relevant: list[Posting], labels: dict[str, PostingLabel]) -> EmployerStats:
    """Top 5 direct employers by unique relevant postings; agencies and undisclosed excluded."""
    total = len(relevant)
    groups: dict[str, list[Posting]] = defaultdict(list)
    undisclosed = 0
    for p in relevant:
        if is_undisclosed(p.company):
            undisclosed += 1
        else:
            groups[norm_company(p.company)].append(p)

    direct: list[tuple[str, list[Posting]]] = []
    agency_names: list[tuple[int, str]] = []
    agency_postings = 0
    for posts in groups.values():
        spellings = Counter((p.company or "").strip() for p in posts)
        display = sorted(spellings.items(), key=lambda kv: (-kv[1], kv[0].casefold(), kv[0]))[0][0]
        flagged = sum(1 for p in posts if (lb := labels.get(p.id)) is not None and lb.is_agency)
        if is_known_agency(display) or flagged / len(posts) >= AGENCY_FLAG_SHARE:
            agency_postings += len(posts)
            agency_names.append((len(posts), display))
        else:
            direct.append((display, posts))

    direct.sort(key=lambda d: (-len(d[1]), d[0].casefold(), d[0]))
    top = direct[:TOP_EMPLOYERS_N]
    evidence = [p.id for _, posts in top for p in posts][:MAX_EVIDENCE_IDS]
    return EmployerStats(
        top_direct=[EmployerCount(name=n, count=len(ps), share=_pct(len(ps), total)) for n, ps in top],
        distinct_direct_employers=len(direct),
        top1_share=_pct(len(direct[0][1]), total) if direct else 0.0,
        agency_share=_pct(agency_postings, total),
        undisclosed_share=_pct(undisclosed, total),
        agency_names=[n for _, n in sorted(agency_names, key=lambda a: (-a[0], a[1].casefold()))],
        insufficient=not direct,
        evidence_ids=evidence,
    )

"""Hiring outlook: the ordered rule rows 0-4 and the outlook confidence (PRD §4.7, R15, A-18, A-34)."""

from __future__ import annotations

from scout.constants import (
    AGENCY_BRANCH_EMPLOYERS,
    AGENCY_BRANCH_MIN_N,
    AGENCY_BRANCH_SHARE,
    COMPETITIVE_EMPLOYERS,
    CONF_HIGH_N,
    CONF_TOP1_SHARE_MAX,
    MAX_BROADEN,
    NEAR_EMPLOYERS,
    NEAR_STALE,
    OUTLOOK_HIGH_AGENCY_MAX,
    REASON_MAX_CHARS,
    STALE_ROW_ENABLED,
    STALE_THRESHOLD,
    TARGET_POSTINGS,
    THIN_DATA_N,
    THIN_PREFIX,
)
from scout.schemas import Confidence, EmployerStats, OutlookLabel, OutlookResult, RecencyStats


def _cut(text: str) -> str:
    return text.replace("\n", " ")[:REASON_MAX_CHARS]


def _template(row: int, label: OutlookLabel, *, n: int, e: int, stale: float | None,
              agency: float, agency_branch: bool, fetch_stopped: bool) -> str:
    """§4.7 fallback: "{label}: {row phrase} ({value}); based on {n} relevant postings."."""
    tail = f"; based on {n} relevant postings."
    if row == 0:
        return _cut(f"{THIN_PREFIX.format(n=n)}; labelled {label}.")
    if row == 1:
        phrase = f"{stale:.1f}% of dated postings are 31-60 days old, so ads stay open"
    elif row == 2 and agency_branch:
        phrase = f"{e} direct employers plus agencies posting {agency:.1f}% of ads are competing"
    elif row == 2:
        phrase = f"{e} direct employers are hiring for this profile"
    elif row == 3:
        phrase = "few relevant postings even after widening the search twice"
    else:
        phrase = f"only {e} direct employers are competing for this profile"
    text = f"{label}: {phrase}{tail}"
    if fetch_stopped:
        text = text[:-1] + "; data is partial (fetch stopped early)."
    return _cut(text)


def compute_outlook(*, n: int, recency: RecencyStats, employers: EmployerStats,
                    broaden_attempts: int, fetch_stopped: bool, widened: bool,
                    stale_enabled: bool = STALE_ROW_ENABLED) -> OutlookResult:
    """Apply the §4.7 rule rows in order, then the outlook-confidence table (never changes the label)."""
    e = employers.distinct_direct_employers
    agency = employers.agency_share
    stale = recency.stale_share if stale_enabled else None
    stale_ok = stale is not None
    scarce = broaden_attempts >= MAX_BROADEN and n < TARGET_POSTINGS
    stopped = fetch_stopped and n < TARGET_POSTINGS
    full_branch = e >= COMPETITIVE_EMPLOYERS
    agency_rule = e >= AGENCY_BRANCH_EMPLOYERS and agency >= AGENCY_BRANCH_SHARE and n >= AGENCY_BRANCH_MIN_N

    label: OutlookLabel
    if n < THIN_DATA_N:
        row, label = 0, "Hard to fill"
    elif stale_ok and stale >= STALE_THRESHOLD:  # type: ignore[operator]
        row, label = 1, "Hard to fill"
    elif full_branch or agency_rule:
        row, label = 2, "Competitive"
    elif scarce:
        row, label = 3, "Hard to fill"
    else:
        row, label = 4, "Favourable"
    agency_branch = row == 2 and not full_branch

    # ---- outlook confidence -----------------------------------------------------
    conf: Confidence
    if row == 0:
        conf, conf_reason = "Low", THIN_PREFIX.format(n=n)
    elif stopped:
        conf, conf_reason = "Low", f"Low: fetching stopped early with {n} relevant postings; data is partial"
    else:
        why: list[str] = []
        if label != "Competitive":
            why.append(f"{label} infers supply or time-to-hire, never High")
        if n < CONF_HIGH_N:
            why.append(f"{n} relevant postings")
        if not stale_ok:
            why.append("stale share not computable")
        elif NEAR_STALE[0] <= stale <= NEAR_STALE[1]:  # type: ignore[operator]
            why.append(f"stale {stale:.1f}% near the cut-off")
        if NEAR_EMPLOYERS[0] <= e <= NEAR_EMPLOYERS[1]:
            why.append(f"{e} direct employers near the cut-off")
        if agency_branch:
            why.append("agency branch fired")
        if employers.top1_share > CONF_TOP1_SHARE_MAX:
            why.append(f"top employer {employers.top1_share:.1f}%")
        if agency > OUTLOOK_HIGH_AGENCY_MAX:
            why.append(f"agencies {agency:.1f}%")
        if widened:
            why.append("search area widened")
        if why:
            conf, conf_reason = "Medium", "Medium: " + "; ".join(why)
        else:
            conf = "High"
            conf_reason = f"High: {e} direct employers observed across {n} relevant postings"

    return OutlookResult(
        label=label, row=row, confidence=conf, confidence_reason=_cut(conf_reason),
        reason_template=_template(row, label, n=n, e=e, stale=stale, agency=agency,
                                  agency_branch=agency_branch, fetch_stopped=stopped),
        n=n, stale=stale, direct_employers=e, agency_share=agency, scarce=scarce,
        fetch_stopped=stopped, agency_branch=agency_branch, stale_computable=stale_ok,
    )

"""N13 `render_export`: JSON / Markdown / transcript / evidence CSV / PDF files (PRD §4.2 N13, §4.8F, NFR-13).

Files go to `<SCOUT_OUTPUT_DIR>/<thread_id>/` in UTF-8. A disk error keeps the brief in state,
records `EXPORT_FAILED` in `errors` and ends `completed_with_warnings` (EC-24, UT-REN-03).
The PDF report is best effort: if it fails, a `PDF_EXPORT_FAILED` warning is recorded, the other
files are kept and the `pdf` path key is left out.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

from scout.progress import emit
from scout.render.markdown import render_markdown
from scout.schemas import MarketBrief, Posting, PostingLabel, QAPair, RunIssue
from scout.settings import get_settings

EVIDENCE_COLUMNS = ("id", "title", "company", "created", "url")
PATH_KEYS = {"brief.json": "json", "brief.md": "md", "transcript.md": "transcript", "evidence.csv": "evidence",
             "brief.pdf": "pdf"}
PDF_NAME = "brief.pdf"

log = logging.getLogger(__name__)


def output_dir(state: dict[str, Any]) -> Path:
    thread = str(state.get("thread_id") or "").strip() or "run"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in thread)
    return Path(get_settings().scout_output_dir) / safe


def transcript_markdown(state: dict[str, Any]) -> str:
    """The clarification Q&A, or "No clarifying questions were needed", plus the thread id."""
    qas: list[QAPair] = list(state.get("questions_and_answers") or [])
    lines = ["# Clarification transcript", "", f"Thread id: `{state.get('thread_id') or ''}`", "",
             f"Request: {state.get('user_request') or state.get('role') or ''}", ""]
    if not qas:
        lines.append("No clarifying questions were needed.")
    for qa in qas:
        lines.append(f"**Q ({qa.question_id or '?'}, pause {qa.attempt}):** {qa.question}")
        if qa.answered:
            lines.append(f"**A:** {qa.answer}")
        else:
            lines.append(f"**A:** (no answer; default applied: {qa.default_applied or 'none'})")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def evidence_rows(state: dict[str, Any], brief: MarketBrief) -> list[Posting]:
    """Every relevant posting analysed, plus any cited evidence id not among them (no snippets, R21)."""
    unique: dict[str, Posting] = state.get("unique_postings") or {}
    labels: dict[str, PostingLabel] = state.get("batch_results") or {}
    ids = [i for i in unique if (lb := labels.get(i)) is not None and lb.relevance == "relevant"]
    cited = [pid for ins in brief.insights for pid in ins.evidence_posting_ids]
    for pid in cited:
        if pid in unique and pid not in ids:
            ids.append(pid)
    return [unique[i] for i in ids]


def evidence_csv(postings: list[Posting]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(EVIDENCE_COLUMNS)
    for p in postings:
        w.writerow([p.id, p.title, p.company or "", p.created.isoformat() if p.created else "", p.url])
    return buf.getvalue()


def write_store(store: Any, state: dict[str, Any]) -> None:
    """Long-term memory write (§4.9): remember the user's currency and country for the next run.

    Only explicit choices are stored: a currency the user asked for, and the country the run used.
    Merges with what is there; never raises (memory is a convenience, not part of the brief)."""
    if store is None:
        return
    from scout.nodes.intake import STORE_KEY, read_preferences

    user_id = str(state.get("user_id") or "local")
    prefs = read_preferences(store, user_id)
    new = dict(prefs)
    if state.get("requested_currency"):
        new["preferred_currency"] = str(state["requested_currency"]).upper()
    if state.get("country"):
        new["default_country"] = str(state["country"])
    if new == prefs:
        return
    try:
        store.put(("users", user_id, "preferences"), STORE_KEY, new)
    except Exception:  # noqa: BLE001
        pass


def write_pdf(brief: MarketBrief, folder: Path) -> tuple[str | None, RunIssue | None]:
    """Best-effort PDF report: (path, None) on success, (None, warning) on any failure."""
    try:
        from scout.render.pdf import render_pdf

        return str(render_pdf(brief, folder / PDF_NAME)), None
    except Exception as e:  # noqa: BLE001 - the PDF must never fail the run
        log.warning("PDF export failed: %s", e)
        return None, RunIssue(code="PDF_EXPORT_FAILED",
                              message=f"The PDF report could not be written ({type(e).__name__}: {e})")


def render_export(state: dict[str, Any], *, store=None) -> dict:  # noqa: ANN001 - unannotated so LangGraph injects the store
    """N13: write the four text files plus the PDF report; status completed / completed_with_warnings."""
    brief: MarketBrief | None = state.get("market_brief")
    if brief is None:
        return {"execution_status": "failed", "export_paths": {},
                "errors": [RunIssue(code="NO_BRIEF", message="No brief was produced, so nothing was exported")]}
    emit("render_export", message="Writing the brief files")
    folder = output_dir(state)
    unique: dict[str, Posting] = state.get("unique_postings") or {}
    files = {
        "brief.json": brief.model_dump_json(indent=2, exclude_none=False),
        "brief.md": render_markdown(brief, evidence=unique),
        "transcript.md": transcript_markdown(state),
        "evidence.csv": evidence_csv(evidence_rows(state, brief)),
    }
    paths: dict[str, str] = {}
    errors: list[RunIssue] = []
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            path = folder / name
            with path.open("w", encoding="utf-8", newline="") as f:
                f.write(content)
            paths[PATH_KEYS[name]] = str(path)
    except OSError as e:
        errors.append(RunIssue(code="EXPORT_FAILED",
                               message=f"Could not write the brief files to {folder} ({type(e).__name__}: {e})"))
    warnings: list[RunIssue] = []
    if not errors:
        pdf_path, issue = write_pdf(brief, folder)
        if pdf_path is not None:
            paths[PATH_KEYS[PDF_NAME]] = pdf_path
        if issue is not None:
            warnings.append(issue)
    write_store(store, state)
    has_warnings = (bool(state.get("warnings")) or bool(errors) or bool(warnings)
                    or bool(brief.run_notes.warnings))
    out: dict[str, Any] = {"export_paths": paths,
                           "execution_status": "completed_with_warnings" if has_warnings else "completed"}
    if errors:
        out["errors"] = errors
    if warnings:
        out["warnings"] = warnings
    return out

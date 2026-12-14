"""Local web UI: FastAPI + plain HTML/JS over the same compiled graph the CLI uses.

    uv run scout web            # http://127.0.0.1:8000

Each run streams in a background thread; the page polls `GET /api/runs/{id}` once a second.
A clarification pause (`interrupt()`) shows up as `state="paused"` with its questions; the page
posts the answers to `/resume`, which continues the same thread with `Command(resume=...)`.
Runs live in memory (like the InMemorySaver checkpointer): a server restart forgets them.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from scout.constants import MAX_ANSWER_CHARS, MAX_CLARIFY
from scout.progress import format_event
from scout.schemas import ClarificationInterrupt, ClarificationResume, MarketBrief

STATIC = Path(__file__).parent / "static"
FILE_NAMES = {"json": "brief.json", "md": "brief.md", "transcript": "transcript.md", "evidence": "evidence.csv"}
STOP_TEXT = {
    "cancelled": "Run cancelled at your request.",
    "stopped_not_a_job": "This doesn't look like a hiring request.",
    "stopped_unsupported_market": "That market isn't supported by the job source.",
    "failed": "The run failed; no brief was produced.",
}


class StartBody(BaseModel):
    request: str = Field(min_length=1, max_length=500)


class ResumeBody(BaseModel):
    nonce: str
    action: Literal["answer", "skip", "cancel"] = "answer"
    answers: dict[str, str] = Field(default_factory=dict)


class Run:
    def __init__(self, thread_id: str, request: str) -> None:
        self.id = thread_id
        self.request = request
        self.lines: list[str] = []
        self.state: Literal["running", "paused", "done", "error"] = "running"
        self.interrupt: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.created = time.time()
        self.qa: list[dict[str, str]] = []        # answers given at each pause, for the chat transcript


def _money(v: float | None, cur: str | None) -> str | None:
    from scout.render.markdown import format_money

    return None if v is None else format_money(float(v), cur)


def brief_view(brief: MarketBrief) -> dict[str, Any]:
    """The brief with every number pre-formatted by the Markdown renderer's own helpers."""
    from scout.render.markdown import _currency, _place, format_metric_value

    cur = _currency(brief)
    rec = brief.recommendations
    band = rec.recommended_salary_band
    return {
        "title": f"{brief.request.role}, {_place(brief)}",
        "scope": brief.search_scope.model_dump(),
        "outlook": brief.hiring_outlook.model_dump(),
        "summary": brief.summary,
        "key_numbers": [{"name": m.name, "text": format_metric_value(m, cur)} for m in brief.key_numbers],
        "insights": [{
            "dimension": i.dimension, "statement": i.statement, "confidence": i.confidence,
            "confidence_reason": i.confidence_reason, "posting_count": i.posting_count, "caveat": i.caveat,
            "metrics": [{"name": m.name, "text": format_metric_value(m, cur)} for m in i.metrics],
        } for i in brief.insights],
        "recommendations": {
            "title": rec.suggested_job_title, "title_count": rec.suggested_job_title_posting_count,
            "band": None if band is None else {
                "currency": band.currency, "n": band.n_used, "label": band.label,
                "p25": _money(band.p25, band.currency), "median": _money(band.median, band.currency),
                "p75": _money(band.p75, band.currency)},
            "band_note": rec.salary_band_note, "skills": rec.top_skills_for_jd,
            "alternative_titles": [a.model_dump() for a in rec.alternative_titles], "rationale": rec.rationale,
        },
        "notes": {
            "qa": [q.model_dump() for q in brief.run_notes.questions_and_answers],
            "funnel": brief.run_notes.funnel.model_dump(),
            "assumptions": brief.run_notes.assumptions_made,
            "warnings": [w.model_dump() for w in brief.run_notes.warnings],
            "api_calls": brief.run_notes.api_calls, "broaden_attempts": brief.run_notes.broaden_attempts,
            "models": brief.run_notes.models_used,
        },
        "data_source": brief.data_source.model_dump(),
    }


def _saved_runs() -> dict[str, dict[str, Any]]:
    """Finished runs on disk (outputs/<thread_id>/brief.json): the sidebar history survives restarts."""
    from scout.settings import get_settings

    out: dict[str, dict[str, Any]] = {}
    root = Path(get_settings().scout_output_dir)
    if not root.is_dir():
        return out
    for d in root.iterdir():
        bj = d / "brief.json"
        if not bj.is_file():
            continue
        request = None
        tr = d / "transcript.md"
        if tr.is_file():
            m = re.search(r"^Request: (.+)$", tr.read_text(encoding="utf-8"), re.M)
            request = m.group(1).strip() if m else None
        out[d.name] = {"dir": d, "brief_path": bj, "request": request, "mtime": bj.stat().st_mtime}
    return out


def _load_saved(rid: str, info: dict[str, Any]) -> dict[str, Any] | None:
    try:
        brief = MarketBrief.model_validate_json(info["brief_path"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = {k: f"/api/runs/{rid}/files/{k}" for k, n in FILE_NAMES.items() if (info["dir"] / n).is_file()}
    req = info["request"] or f"{brief.request.role}, {brief.request.location or brief.request.country}"
    qa = [{"q": q.question, "a": q.answer or "(default)"} for q in brief.run_notes.questions_and_answers]
    return {"id": rid, "request": req, "state": "done", "lines": [], "next": 0, "interrupt": None,
            "qa": qa, "max_pauses": MAX_CLARIFY, "max_answer_chars": MAX_ANSWER_CHARS,
            "result": {"status": "completed", "brief": brief_view(brief), "files": files}}


def create_app(graph: Any = None) -> FastAPI:
    from scout.graph import build_graph, run_config

    app = FastAPI(title="Talent Market Scout")
    app.state.graph = graph if graph is not None else build_graph()
    runs: dict[str, Run] = {}

    def drive(run: Run, payload: Any) -> None:
        g, cfg = app.state.graph, run_config(run.id)
        try:
            for chunk in g.stream(payload, cfg, stream_mode=["updates", "custom"]):
                line = format_event(chunk)
                if line:
                    with run.lock:
                        run.lines.append(line)
            snap = g.get_state(cfg)
            if snap.interrupts:
                intr = ClarificationInterrupt.model_validate(snap.interrupts[0].value)
                with run.lock:
                    run.interrupt = intr.model_dump(mode="json")
                    run.state = "paused"
                return
            values = dict(snap.values)
            status = values.get("execution_status") or "failed"
            brief = values.get("market_brief")
            result: dict[str, Any] = {"status": status}
            if brief is not None and status in ("completed", "completed_with_warnings"):
                result["brief"] = brief_view(brief)
                result["files"] = {k: f"/api/runs/{run.id}/files/{k}"
                                   for k in (values.get("export_paths") or {}) if k in FILE_NAMES}
                app.state.paths = getattr(app.state, "paths", {})
                app.state.paths[run.id] = values.get("export_paths") or {}
            else:
                issues = list(values.get("errors") or []) or list(values.get("warnings") or [])[-3:]
                result["message"] = STOP_TEXT.get(status, f"Run ended with status {status}.")
                result["issues"] = [f"{i.code}: {i.message}" for i in issues]
            with run.lock:
                run.result, run.state = result, "done"
        except Exception as e:  # noqa: BLE001 - surface the type only (never URLs or keys)
            with run.lock:
                run.result = {"status": "failed", "message": f"The run failed ({type(e).__name__})."}
                run.state = "error"

    def start(run: Run, payload: Any) -> None:
        threading.Thread(target=drive, args=(run, payload), daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.post("/api/runs")
    def create(body: StartBody) -> dict[str, str]:
        from scout.nodes.intake import validate_request

        try:
            text = validate_request(body.request)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        tid = str(uuid.uuid4())
        run = runs[tid] = Run(tid, text)
        start(run, {"user_request": text, "user_id": "web", "thread_id": tid})
        return {"id": tid}

    @app.get("/api/history")
    def history() -> list[dict[str, Any]]:
        items: dict[str, dict[str, Any]] = {}
        for rid, info in _saved_runs().items():
            items[rid] = {"id": rid, "title": info["request"] or rid[:8], "time": info["mtime"], "state": "done"}
        for rid, run in runs.items():
            items[rid] = {"id": rid, "title": run.request, "time": run.created, "state": run.state}
        return sorted(items.values(), key=lambda x: x["time"], reverse=True)

    @app.get("/api/runs/{rid}")
    def status(rid: str, since: int = 0) -> dict[str, Any]:
        run = runs.get(rid)
        if run is None:
            info = _saved_runs().get(rid)
            saved = _load_saved(rid, info) if info else None
            if saved is None:
                raise HTTPException(404, "Unknown run.")
            return saved
        with run.lock:
            return {"id": run.id, "request": run.request, "state": run.state, "lines": run.lines[since:], "qa": run.qa,
                    "next": len(run.lines), "interrupt": run.interrupt if run.state == "paused" else None,
                    "max_pauses": MAX_CLARIFY, "max_answer_chars": MAX_ANSWER_CHARS, "result": run.result}

    @app.post("/api/runs/{rid}/resume")
    def resume(rid: str, body: ResumeBody) -> dict[str, str]:
        run = runs.get(rid)
        if run is None:
            raise HTTPException(404, "Unknown run.")
        with run.lock:
            if run.state != "paused" or run.interrupt is None:
                raise HTTPException(409, "This run is not waiting for answers.")
            ids = {q["id"] for q in run.interrupt["questions"]}
            answers = {k: v.strip()[:MAX_ANSWER_CHARS] for k, v in body.answers.items() if k in ids and v.strip()}
            action = body.action if (body.action != "answer" or answers) else "skip"
            try:
                res = ClarificationResume(nonce=body.nonce, action=action,
                                          answers=answers if action == "answer" else {})
            except ValidationError as e:
                raise HTTPException(400, f"Invalid answers: {e.errors()[0].get('msg')}") from None
            qs = {q["id"]: q["text"] for q in run.interrupt["questions"]}
            if action == "answer":
                run.qa += [{"q": t, "a": answers.get(i, "(default)")} for i, t in qs.items()]
            else:
                run.qa.append({"q": "Clarifying questions", "a": "skipped (defaults)" if action == "skip" else "cancelled"})
            run.state, run.interrupt = "running", None
        from langgraph.types import Command

        start(run, Command(resume=res.model_dump()))
        return {"ok": "resumed"}

    @app.get("/api/runs/{rid}/files/{kind}")
    def file(rid: str, kind: str) -> FileResponse:
        path = (getattr(app.state, "paths", {}).get(rid) or {}).get(kind)
        if not path and kind in FILE_NAMES:
            info = _saved_runs().get(rid)
            path = str(info["dir"] / FILE_NAMES[kind]) if info else None
        if not path or kind not in FILE_NAMES or not Path(path).is_file():
            raise HTTPException(404, "File not found.")
        return FileResponse(path, filename=FILE_NAMES[kind])

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")

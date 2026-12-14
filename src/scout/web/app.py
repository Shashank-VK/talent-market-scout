"""Local web UI: FastAPI + plain HTML/JS over the same compiled graph the CLI uses.

    uv run scout web            # http://127.0.0.1:8000

Each run streams in a background thread; the page polls `GET /api/runs/{id}` once a second.
A pause (`interrupt()`: clarifying questions, or "may I widen the area?") shows up as
`state="paused"` with its questions; the page posts the answers to `/resume`, which continues the
same thread with `Command(resume=...)`. `/stop` ends a running run after its current step.
Progress (percent, stage, time left) is estimated from the node updates the stream reports.
Live runs are in memory (like the InMemorySaver checkpointer); finished runs reload from outputs/.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from scout.constants import MAX_ANSWER_CHARS, MAX_CLARIFY
from scout.progress import format_event
from scout.schemas import ClarificationInterrupt, ClarificationResume, MarketBrief
from scout.web.guard import Guard, client_ip, install

STATIC = Path(__file__).parent / "static"
FILE_NAMES = {"pdf": "brief.pdf", "json": "brief.json", "md": "brief.md", "transcript": "transcript.md",
              "evidence": "evidence.csv"}
STEPS_FILE = "steps.json"
OWNER_FILE = "owner.txt"          # public mode: which visitor a saved run belongs to
SAMPLE_PREFIX = "sample-"
STOP_TEXT = {
    "cancelled": "Run cancelled at your request.",
    "stopped_not_a_job": "This doesn't look like a hiring request.",
    "stopped_unsupported_market": "That market isn't supported by the job source.",
    "failed": "The run failed; no brief was produced.",
    "stopped": "Stopped. Nothing was saved.",
}

# ---- progress estimate -------------------------------------------------------------
# (stage after this node finishes, label). Percent bands per stage; a broadened pass re-uses the
# search/screen bands squeezed into what is left below "computing", so the bar never goes back.
NEXT_STAGE = {
    "gate_request": ("reading", "Reading your request"),
    "intake": ("reading", "Reading your request"),
    "assess_request": ("planning", "Planning the search"),
    "clarify": ("reading", "Reading your answers"),
    "plan_search": ("searching", "Searching job postings"),
    "review_plan": ("searching", "Searching job postings"),
    "fetch_agent": ("searching", "Searching job postings"),
    "tools": ("searching", "Searching job postings"),
    "broaden_search": ("searching", "Searching more job titles and dates"),
    "dedupe": ("screening", "Reading and labelling postings"),
    "screen_batch": ("screening", "Reading and labelling postings"),
    "join_batches": ("computing", "Checking there's enough data"),
    "aggregate": ("writing", "Writing the brief"),
    "write_brief": ("saving", "Saving the report"),
    "render_export": ("saving", "Saving the report"),
}
BANDS = {"reading": (0, 6), "checking": (0, 3), "clarifying": (3, 6), "planning": (6, 10), "searching": (10, 40),
         "screening": (40, 75), "computing": (75, 80), "writing": (80, 95), "saving": (95, 99)}
PRIOR_TOTAL_S = 100.0      # a typical run end to end, used until enough of this run is seen


class StartBody(BaseModel):
    request: str = Field(min_length=1, max_length=500)
    review_plan: bool = False          # opt-in second pause: approve / edit the search plan


class AuthBody(BaseModel):
    code: str = Field(min_length=1, max_length=200)


class ResumeBody(BaseModel):
    nonce: str
    action: Literal["answer", "skip", "cancel"] = "answer"
    answers: dict[str, str] = Field(default_factory=dict)


class Run:
    def __init__(self, thread_id: str, request: str, owner: str | None = None) -> None:
        self.id = thread_id
        self.owner = owner
        self.request = request
        self.lines: list[str] = []
        self.state: Literal["running", "paused", "done", "error"] = "running"
        self.interrupt: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.created = time.time()
        self.qa: list[dict[str, str]] = []        # answers given at each pause, for the chat transcript
        self.title = "New research…"
        self.stop = False
        # progress bookkeeping
        self.stage, self.label, self.pct = "checking", "Checking the request", 1.0
        self.active_s, self.since = 0.0, time.time()   # time spent running (pauses excluded)
        self.tool_calls, self.batches, self.batches_done, self.passes = 0, 0, 0, 1
        self.floor = 0.0

    def progress(self) -> dict[str, Any] | None:
        if self.state != "running":
            return None
        elapsed = self.active_s + (time.time() - self.since)
        pct = max(1.0, min(self.pct, 99.0))
        prior = PRIOR_TOTAL_S * (100 - pct) / 100
        observed = elapsed * (100 - pct) / pct if pct >= 3 else prior
        w = min(1.0, pct / 35)
        eta = w * observed + (1 - w) * prior
        return {"pct": round(pct, 1), "stage": self.stage, "label": self.label,
                "eta_s": int(max(3, round(eta / 5) * 5)) if pct >= 2 else None}

    def advance(self, node: str, upd: dict[str, Any]) -> None:
        """Move the estimate forward after `node` finished (called under the lock)."""
        if node == "tools":
            self.tool_calls += 1
        elif node == "dedupe":
            self.batches += int(upd.get("batches_dispatched") or 0)
        elif node == "screen_batch":
            self.batches_done += 1
        elif node == "broaden_search":
            self.passes += 1
            self.floor = self.pct
        elif node == "gate_request":
            kind = upd.get("gate_kind")
            if kind in ("greeting", "off_topic"):
                self.title = "Greeting" if kind == "greeting" else "Off-topic request"
        elif node == "intake" and upd.get("role"):
            loc = (upd.get("location") or "").strip()
            role = str(upd["role"]).strip()
            self.title = f"{role} · {_tidy_place(loc)}" if loc else role
        nxt = NEXT_STAGE.get(node)
        if not nxt:
            return
        stage, label = nxt
        lo, hi = BANDS[stage]
        frac = 0.6                            # single-step stages: most of their band once entered
        if stage == "searching":
            frac = min(1.0, self.tool_calls / 4)
        elif stage == "screening":
            frac = self.batches_done / self.batches if self.batches else 0.0
        if self.passes > 1 and stage in ("searching", "screening"):
            end = self.floor + (97 - self.floor) * 0.5   # another pass: half of what is left
            mid = self.floor + (end - self.floor) * 0.4
            lo, hi = (self.floor, mid) if stage == "searching" else (mid, end)
        self.stage, self.label = stage, label
        self.pct = max(self.pct, lo + (hi - lo) * frac)

    def pause_clock(self) -> None:
        self.active_s += time.time() - self.since

    def resume_clock(self) -> None:
        self.since = time.time()


def _tidy_place(loc: str) -> str:
    """'koppal , karnatka' -> 'Koppal, Karnatka' (display only)."""
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    return ", ".join(p if any(c.isupper() for c in p) else p.title() for p in parts)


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
                "p75": _money(band.p75, band.currency),
                "p25_raw": band.p25, "median_raw": band.median, "p75_raw": band.p75},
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
        "seniority_mix": _seniority_mix(brief),
    }


def _seniority_mix(brief: MarketBrief) -> list[dict[str, Any]]:
    for i in brief.insights:
        if i.dimension == "seniority":
            rows = [(m.name, float(m.value)) for m in i.metrics
                    if isinstance(m.value, (int, float)) and m.unit == "postings" and m.value > 0]
            total = sum(v for _, v in rows)
            return [{"label": n, "count": int(v), "share_pct": round(100 * v / total, 1)} for n, v in rows] if total else []
    return []


def _title_for(brief: MarketBrief) -> str:
    loc = brief.request.location or brief.request.country or ""
    return f"{brief.request.role} · {_tidy_place(loc)}" if loc else brief.request.role


def _saved_runs(*, samples: bool = False) -> dict[str, dict[str, Any]]:
    """Finished runs on disk (outputs/<thread_id>/brief.json): the sidebar history survives restarts.

    With `samples`, the committed sample runs (samples/<name>/) are listed too, as `sample-<name>`.
    """
    from scout.settings import REPO_ROOT, get_settings

    out: dict[str, dict[str, Any]] = {}
    roots = [("", Path(get_settings().scout_output_dir))]
    if samples:
        roots.append((SAMPLE_PREFIX, REPO_ROOT / "samples"))
    for prefix, root in roots:
        if root.is_dir():
            out.update(_scan(root, prefix))
    return out


def _scan(root: Path, prefix: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in root.iterdir():
        bj = d / "brief.json"
        if not bj.is_file():
            continue
        request = None
        tr = d / "transcript.md"
        if tr.is_file():
            m = re.search(r"^Request: (.+)$", tr.read_text(encoding="utf-8"), re.M)
            request = m.group(1).strip() if m else None
        title = None
        try:
            req = json.loads(bj.read_text(encoding="utf-8")).get("request") or {}
            loc = req.get("location") or req.get("country") or ""
            title = f"{req['role']} · {_tidy_place(loc)}" if loc else req.get("role")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        owner = None
        try:
            owner = (d / OWNER_FILE).read_text(encoding="utf-8").strip() or None
        except OSError:
            pass
        title = f"Sample · {title}" if prefix and title else title
        out[prefix + d.name] = {"dir": d, "brief_path": bj, "request": request, "title": title, "owner": owner,
                                "sample": bool(prefix), "mtime": 0.0 if prefix else bj.stat().st_mtime}
    return out


def _load_saved(rid: str, info: dict[str, Any]) -> dict[str, Any] | None:
    try:
        brief = MarketBrief.model_validate_json(info["brief_path"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = {k: f"/api/runs/{rid}/files/{k}" for k, n in FILE_NAMES.items() if (info["dir"] / n).is_file()}
    req = info["request"] or f"{brief.request.role}, {brief.request.location or brief.request.country}"
    qa = [{"q": q.question, "a": q.answer or (q.default_applied or "(default)"),
           "kind": "widen_area" if q.question.startswith("I found only")
           else "plan_review" if q.question_id and q.question.startswith(("Job titles to search:", "Area:", "How recent:"))
           else "clarification"}
          for q in brief.run_notes.questions_and_answers]
    lines: list[str] = []
    try:
        lines = [str(x) for x in json.loads((info["dir"] / STEPS_FILE).read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        pass
    return {"id": rid, "request": req, "title": _title_for(brief), "state": "done", "lines": lines,
            "next": len(lines), "interrupt": None, "qa": qa, "max_pauses": MAX_CLARIFY,
            "max_answer_chars": MAX_ANSWER_CHARS, "stopping": False, "progress": None,
            "result": {"status": "completed", "brief": brief_view(brief), "files": files}}


def _save_steps(paths: dict[str, str], lines: list[str], owner: str | None = None) -> None:
    """Keep the step list (and, in public mode, the owner) next to the brief for reopened chats."""
    j = paths.get("json")
    if not j:
        return
    try:
        (Path(j).parent / STEPS_FILE).write_text(json.dumps(lines, ensure_ascii=False, indent=0), encoding="utf-8")
        if owner:
            (Path(j).parent / OWNER_FILE).write_text(owner, encoding="utf-8")
    except OSError:
        pass


def create_app(graph: Any = None, guard: Guard | None = None) -> FastAPI:
    from scout.graph import build_graph, run_config

    guard = guard or Guard.from_settings()
    docs = {} if not guard.public else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="Talent Market Scout", **docs)
    install(app, guard)
    app.state.guard = guard
    if graph is None:
        from scout.store import default_store

        graph = build_graph(store=default_store())     # remembers currency / country between runs
    app.state.graph = graph
    runs: dict[str, Run] = {}

    def drive(run: Run, payload: Any) -> None:
        g, cfg = app.state.graph, run_config(run.id)
        try:
            stream = g.stream(payload, cfg, stream_mode=["updates", "custom"])
            for chunk in stream:
                line = format_event(chunk)
                with run.lock:
                    if line:
                        run.lines.append(line)
                    mode, data = chunk if isinstance(chunk, tuple) else ("updates", chunk)
                    if mode == "updates" and isinstance(data, dict):
                        for node, upd in data.items():
                            if not node.startswith("__"):
                                run.advance(node, upd if isinstance(upd, dict) else {})
                    stop = run.stop
                if stop:
                    stream.close()
                    with run.lock:
                        run.result = {"status": "stopped", "message": STOP_TEXT["stopped"]}
                        run.state = "done"
                    return
            snap = g.get_state(cfg)
            if snap.interrupts:
                intr = ClarificationInterrupt.model_validate(snap.interrupts[0].value)
                with run.lock:
                    if run.stop:
                        run.result, run.state = {"status": "stopped", "message": STOP_TEXT["stopped"]}, "done"
                        return
                    run.interrupt = intr.model_dump(mode="json")
                    run.pause_clock()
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
                _save_steps(values.get("export_paths") or {}, run.lines, run.owner if guard.public else None)
                run.title = _title_for(brief)
            elif status == "stopped_not_a_job" and values.get("assistant_reply"):
                result["reply"] = str(values["assistant_reply"])
                result["message"] = STOP_TEXT[status]
            else:
                issues = list(values.get("errors") or []) or list(values.get("warnings") or [])[-3:]
                result["message"] = STOP_TEXT.get(status, f"Run ended with status {status}.")
                result["issues"] = [i.message for i in issues]
            with run.lock:
                run.result, run.state = result, "done"
        except Exception as e:  # noqa: BLE001 - surface the type only (never URLs or keys)
            with run.lock:
                run.result = {"status": "failed", "message": f"The run failed ({type(e).__name__})."}
                run.state = "error"

    def start(run: Run, payload: Any) -> None:
        threading.Thread(target=drive, args=(run, payload), daemon=True).start()

    def me(request: Request) -> str | None:
        return getattr(request.state, "visitor", None)

    def saved_for(request: Request) -> dict[str, dict[str, Any]]:
        """Saved runs this visitor may see: everything locally; own runs + samples in public mode."""
        if not guard.public:
            return _saved_runs()
        vid = me(request)
        return {k: v for k, v in _saved_runs(samples=True).items() if v["sample"] or (vid and v["owner"] == vid)}

    def own_run(rid: str, request: Request) -> Run:
        run = runs.get(rid)
        if run is None or (guard.public and run.owner != me(request)):
            raise HTTPException(404, "Unknown run.")
        return run

    @app.get("/api/config")
    def config(request: Request) -> dict[str, Any]:
        return {"public": guard.public, "needs_code": not guard.has_access(request)}

    @app.post("/api/auth")
    def auth(body: AuthBody, request: Request, response: Response) -> dict[str, str]:
        if not guard.code:
            return {"ok": "open"}
        ip = client_ip(request)
        if not guard.auth_tries.allowed(ip):
            raise HTTPException(429, "Too many attempts. Please wait a few minutes.")
        guard.auth_tries.add(ip)
        if not guard.check_code(body.code):
            raise HTTPException(401, "That code isn't right.")
        guard.grant(request, response, me(request) or "")
        return {"ok": "granted"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.post("/api/runs")
    def create(body: StartBody, request: Request) -> dict[str, str]:
        from scout.nodes.intake import validate_request

        try:
            text = validate_request(body.request)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        ip = client_ip(request)
        running = sum(1 for r in runs.values() if r.state == "running")
        refusal = guard.run_refusal(ip, running)
        if refusal:
            raise HTTPException(429, refusal)
        guard.count_run(ip)
        tid = str(uuid.uuid4())
        vid = me(request)
        run = runs[tid] = Run(tid, text, owner=vid)
        user = f"web-{vid}" if guard.public and vid else "web"     # remembered preferences per visitor
        payload: dict[str, Any] = {"user_request": text, "user_id": user, "thread_id": tid}
        if body.review_plan:
            payload["review_plan"] = True
        start(run, payload)
        return {"id": tid}

    @app.get("/api/history")
    def history(request: Request) -> list[dict[str, Any]]:
        items: dict[str, dict[str, Any]] = {}
        for rid, info in saved_for(request).items():
            items[rid] = {"id": rid, "title": info["title"] or info["request"] or rid[:8], "time": info["mtime"],
                          "state": "done"}
        for rid, run in runs.items():
            if guard.public and run.owner != me(request):
                continue
            items[rid] = {"id": rid, "title": run.title, "time": run.created, "state": run.state}
        return sorted(items.values(), key=lambda x: x["time"], reverse=True)

    @app.get("/api/runs/{rid}")
    def status(rid: str, request: Request, since: int = 0) -> dict[str, Any]:
        run = runs.get(rid)
        if run is not None and guard.public and run.owner != me(request):
            run = None
        if run is None:
            info = saved_for(request).get(rid)
            saved = _load_saved(rid, info) if info else None
            if saved is None:
                raise HTTPException(404, "Unknown run.")
            return saved
        with run.lock:
            return {"id": run.id, "request": run.request, "title": run.title, "state": run.state,
                    "lines": run.lines[since:], "qa": run.qa, "next": len(run.lines),
                    "interrupt": run.interrupt if run.state == "paused" else None,
                    "stopping": run.stop and run.state == "running", "progress": run.progress(),
                    "max_pauses": MAX_CLARIFY, "max_answer_chars": MAX_ANSWER_CHARS, "result": run.result}

    @app.post("/api/runs/{rid}/stop")
    def stop(rid: str, request: Request) -> dict[str, str]:
        run = own_run(rid, request)
        with run.lock:
            if run.state == "paused":          # nothing is running: end it now
                run.stop, run.interrupt = True, None
                run.result, run.state = {"status": "stopped", "message": STOP_TEXT["stopped"]}, "done"
                return {"ok": "stopped"}
            if run.state != "running":
                raise HTTPException(409, "This run is not running.")
            run.stop = True
        return {"ok": "stopping"}

    @app.get("/api/fx")
    def fx(base: str) -> dict[str, Any]:
        from scout.web.fx import get_rates

        rates = get_rates(base)
        if rates is None:
            raise HTTPException(503, "Conversion unavailable right now.")
        return rates

    @app.post("/api/runs/{rid}/resume")
    def resume(rid: str, body: ResumeBody, request: Request) -> dict[str, str]:
        run = own_run(rid, request)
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
            kind = run.interrupt.get("kind", "clarification")
            if action == "answer":
                run.qa += [{"q": t, "a": answers.get(i, "(default)"), "kind": kind} for i, t in qs.items()]
            else:
                if kind == "plan_review":
                    run.qa.append({"q": "Search plan", "kind": kind,
                                   "a": "approved as planned" if action == "skip" else "cancelled"})
                elif kind == "widen_area":
                    run.qa.append({"q": next(iter(qs.values())), "kind": kind,
                                   "a": "No, keep it here" if action == "skip" else "Cancel"})
                else:
                    run.qa.append({"q": "Clarifying questions", "kind": kind,
                                   "a": "skipped (defaults)" if action == "skip" else "cancelled"})
            run.state, run.interrupt = "running", None
            run.resume_clock()
        from langgraph.types import Command

        start(run, Command(resume=res.model_dump()))
        return {"ok": "resumed"}

    @app.get("/api/runs/{rid}/files/{kind}")
    def file(rid: str, kind: str, request: Request) -> FileResponse:
        live = runs.get(rid)
        if live is not None and guard.public and live.owner != me(request):
            raise HTTPException(404, "File not found.")
        path = (getattr(app.state, "paths", {}).get(rid) or {}).get(kind)
        if not path and kind in FILE_NAMES:
            info = saved_for(request).get(rid)
            path = str(info["dir"] / FILE_NAMES[kind]) if info else None
        if not path or kind not in FILE_NAMES or not Path(path).is_file():
            raise HTTPException(404, "File not found.")
        return FileResponse(path, filename=FILE_NAMES[kind])

    return app


def serve(host: str = "127.0.0.1", port: int = 8000, *, proxied: bool = False) -> None:
    """Start the UI. `proxied`: behind a hosting proxy (Render), trust its X-Forwarded-* headers."""
    import uvicorn

    kw: dict[str, Any] = {"proxy_headers": True, "forwarded_allow_ips": "*"} if proxied else {}
    uvicorn.run(create_app(), host=host, port=port, log_level="warning", **kw)

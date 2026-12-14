"""CLI entry point (PRD §4.4 "Run, pause and resume", CLI column; ADR-07; NFR-13 UTF-8).

    scout run "Data Analyst, Bangalore" [--user ID] [--answers '{"q1":"software","q2":"Austin"}']
    scout run "Engineer, Texas" --review-plan   # also pause to approve / edit the search plan

Streams progress, pauses inline for clarification (Enter = default, /skip, /cancel), resumes on the
same thread with `Command(resume=...)`, then prints the outlook, summary and file paths.
Exit code 0 for completed / completed_with_warnings, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any, Callable

from pydantic import ValidationError

from scout.constants import MAX_ANSWER_CHARS, MAX_CLARIFY
from scout.progress import format_event
from scout.schemas import ClarificationInterrupt, ClarificationResume

OK_STATUSES = ("completed", "completed_with_warnings")
STOP_TEXT = {
    "cancelled": "Run cancelled at your request.",
    "stopped_not_a_job": "Stopped: this doesn't look like a hiring request.",
    "stopped_unsupported_market": "Stopped: the market isn't supported by the job source.",
    "failed": "The run failed; no brief was produced.",
}


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scout", description="Talent Market Scout: a hiring-market brief from live postings")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="research one role and location")
    run.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    run.add_argument("--user", default="local", help="user id (for stored preferences)")
    run.add_argument("--answers", default=None,
                     help='answers as JSON, e.g. \'{"q1":"software","q2":"Austin"}\' (non-interactive)')
    run.add_argument("--review-plan", action="store_true",
                     help="pause after planning so you can approve or edit the search plan before any fetch")
    web = sub.add_parser("web", help="start the local web UI")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--host", default="127.0.0.1", help="0.0.0.0 when hosting (e.g. in Docker)")
    web.add_argument("--proxied", action="store_true", help="behind a hosting proxy: trust X-Forwarded-* headers")
    return p


def _print_questions(intr: ClarificationInterrupt) -> None:
    if intr.kind == "plan_review":
        print("\nHere is the search plan. Approve it (Enter on each line keeps it), edit it, or /cancel:")
    elif intr.kind == "widen_area":
        print("\nNot many postings there:")
    else:
        print(f"\nA few questions before searching (pause {intr.attempt} of {MAX_CLARIFY}):")
    for q in intr.questions:
        print(f"  {q.id}. {q.text}")
        if q.options:
            print(f"      options: {' / '.join(q.options)}")
        print(f"      default: {q.default_assumption}")


def ask_interactive(intr: ClarificationInterrupt, read: Callable[[str], str] = input) -> ClarificationResume:
    """Read answers from stdin: empty = default, /skip, /cancel; invalid input re-prompts (no graph call)."""
    _print_questions(intr)
    print("Answer each question (Enter = default, /skip = use all defaults, /cancel = stop).")
    answers: dict[str, str] = {}
    for q in intr.questions:
        while True:
            try:
                text = read(f"{q.id}> ").strip()
            except EOFError:
                return ClarificationResume(nonce=intr.nonce, action="skip")
            if text == "/skip":
                return ClarificationResume(nonce=intr.nonce, action="skip")
            if text == "/cancel":
                return ClarificationResume(nonce=intr.nonce, action="cancel")
            if len(text) > MAX_ANSWER_CHARS:
                print(f"  Please keep the answer under {MAX_ANSWER_CHARS} characters.")
                continue
            if text:
                answers[q.id] = text
            break
    try:
        return ClarificationResume(nonce=intr.nonce, action="answer", answers=answers)
    except ValidationError as e:
        print(f"  Invalid answers ({e.errors()[0].get('msg')}); please try again.")
        return ask_interactive(intr, read)


def scripted_resume(intr: ClarificationInterrupt, answers: dict[str, Any]) -> ClarificationResume:
    """`--answers`: keep the ids asked at this pause; nothing left → skip (defaults)."""
    if intr.kind == "plan_review":       # plan edits live under "plan", so q1/q2 of the clarification never leak in
        answers = answers.get("plan") or {} if isinstance(answers, dict) else {}
        if not isinstance(answers, dict):
            answers = {}
    action = str(answers.get("action", "answer")) if isinstance(answers, dict) else "answer"
    if action in ("skip", "cancel"):
        return ClarificationResume(nonce=intr.nonce, action=action)  # type: ignore[arg-type]
    ids = {q.id for q in intr.questions}
    picked = {k: str(v)[:MAX_ANSWER_CHARS] for k, v in answers.items() if k in ids and str(v).strip()}
    print(f"\nPause {intr.attempt}: answering from --answers {picked or '(defaults)'}")
    for q in intr.questions:
        print(f"  {q.id}. {q.text} -> {picked.get(q.id, '(default) ' + q.default_assumption)}")
    if not picked:
        return ClarificationResume(nonce=intr.nonce, action="skip")
    return ClarificationResume(nonce=intr.nonce, action="answer", answers=picked)


def _stream(graph: Any, payload: Any, config: dict[str, Any]) -> None:
    for chunk in graph.stream(payload, config, stream_mode=["updates", "custom"]):
        line = format_event(chunk)
        if line:
            print(line, flush=True)


def _report(values: dict[str, Any]) -> int:
    status = values.get("execution_status") or "failed"
    brief = values.get("market_brief")
    if status in OK_STATUSES and brief is not None:
        o = brief.hiring_outlook
        print(f"\nHiring outlook: {o.label} — {o.reason}")
        print(f"\n{brief.summary}")
        paths = values.get("export_paths") or {}
        if paths:
            print("\nFiles:")
            for k, v in paths.items():
                print(f"  {k}: {v}")
        else:
            from scout.render.markdown import render_markdown

            print("\nThe files could not be written; the brief follows.\n")
            print(render_markdown(brief, evidence=values.get("unique_postings") or {}))
        for w in brief.run_notes.warnings:
            print(f"  ⚠️ {w.code}: {w.message}")
        print(f"\nStatus: {status}")
        return 0
    reply = (values.get("assistant_reply") or "").strip()
    if status == "stopped_not_a_job" and reply:
        print(f"\n{reply}")
        return 1
    print(f"\n{STOP_TEXT.get(status, f'Run ended with status {status}.')}")
    issues = list(values.get("errors") or []) or list(values.get("warnings") or [])[-3:]
    for i in issues:
        print(f"  {i.code}: {i.message}")
    return 1


def run(request: str, user: str = "local", answers: dict[str, Any] | None = None,
        read: Callable[[str], str] = input, graph: Any = None, review_plan: bool = False) -> int:
    """Start → stream → (pause → answer → resume)* → report. Returns the exit code."""
    from scout.nodes.intake import validate_request   # lazy: owned by another build agent

    try:
        text = validate_request(request)
    except ValueError as e:
        print(str(e))
        return 1
    from langgraph.types import Command

    from scout.graph import build_graph, run_config

    if graph is None:
        from scout.store import default_store

        graph = build_graph(store=default_store())   # remembers currency / country per --user
    thread_id = str(uuid.uuid4())
    config = run_config(thread_id)
    print(f"Researching: {text}  (thread {thread_id})")
    payload: Any = {"user_request": text, "user_id": user, "thread_id": thread_id}
    if review_plan:
        payload["review_plan"] = True
    for _ in range(MAX_CLARIFY + 2):          # each pass ends at an interrupt or at END
        _stream(graph, payload, config)
        snap = graph.get_state(config)
        if not snap.interrupts:
            return _report(dict(snap.values))
        intr = ClarificationInterrupt.model_validate(snap.interrupts[0].value)
        resume = scripted_resume(intr, answers) if answers is not None else ask_interactive(intr, read)
        payload = Command(resume=resume.model_dump())
    print("Too many pauses; stopping.")
    return 1


def main(argv: list[str] | None = None) -> int:
    _utf8()
    args = _parser().parse_args(argv)
    if args.command == "web":
        from scout.web.app import serve

        print(f"Talent Market Scout web UI: http://{args.host}:{args.port}  (Ctrl-C to stop)", flush=True)
        serve(host=args.host, port=args.port, proxied=args.proxied)
        return 0
    answers: dict[str, Any] | None = None
    if args.answers:
        try:
            answers = json.loads(args.answers)
            if not isinstance(answers, dict):
                raise ValueError("expected a JSON object")
        except ValueError as e:
            print(f"--answers must be a JSON object like '{{\"q1\":\"software\"}}' ({e})")
            return 1
    try:
        code = run(args.request, user=args.user, answers=answers, review_plan=args.review_plan)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())

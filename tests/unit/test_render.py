"""UT-REN-01…03 (MD/JSON consistency, empty data, export failure), number formatting, progress, CLI."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FakeLLM, make_factory
from test_write_brief import good, ready

from scout import cli, llm
from scout.nodes.render import render_export
from scout.nodes.write import write_brief
from scout.progress import emit, format_event
from scout.render.markdown import format_money, group_indian, render_markdown, round_thousand
from scout.schemas import MarketBrief, QAPair
from scout.settings import get_settings

_NUM = re.compile(r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\s?L\b)?")


def brief_state(n_rel: int = 30, narrative: Any = None, **kw: Any) -> dict[str, Any]:
    """State after write_brief (template narrative unless a BriefNarrative is given)."""
    responses = [narrative] if narrative is not None else [ValueError("x")] * 3
    llm.set_model_factory(make_factory({}, default=FakeLLM(responses)))
    st = ready(n_rel=n_rel, **kw)
    out = write_brief(st)
    st["market_brief"] = out["market_brief"]
    st["warnings"] = st["warnings"] + out.get("warnings", [])
    return st


def _numbers(text: str) -> list[tuple[float, bool]]:
    return [(float(m.group(1).replace(",", "")), bool(m.group(2))) for m in _NUM.finditer(text)]


def _md_without_evidence(md: str) -> str:
    return re.sub(r"## Evidence.*?(?=## Run notes)", "", md, flags=re.S)


# ---- UT-REN-01: every number in the Markdown is in the JSON ----------------------------------------
@pytest.mark.parametrize("narrative", [None, good()], ids=["template", "llm"])
def test_every_markdown_number_is_in_the_json(narrative):
    st = brief_state(narrative=narrative)
    brief: MarketBrief = st["market_brief"]
    md = _md_without_evidence(render_markdown(brief, evidence=st["unique_postings"]))
    js = brief.model_dump_json(indent=2)
    allowed = {v for v, _ in _numbers(js)}
    missing = []
    for value, lakh in _numbers(md):
        if value in allowed:
            continue
        if lakh and any(abs(value * 1e5 - a) <= 5500 for a in allowed):          # "12.5 L" display of a salary
            continue
        if value >= 1000 and value % 1000 == 0 and any(abs(value - a) <= 500 for a in allowed):
            continue                                                             # salary rounded to 1,000
        missing.append(value)
    assert missing == []


def test_markdown_order_and_elements():
    st = brief_state()
    md = render_markdown(st["market_brief"], evidence=st["unique_postings"])
    heads = ["# Talent market brief", "## Hiring outlook", "## Summary", "## Key numbers", "## Insights",
             "## Recommendations", "## Evidence", "## Run notes", "Job data: JSearch"]
    pos = [md.index(h) for h in heads]
    assert pos == sorted(pos)
    assert "(Medium confidence · 30 postings)" in md
    assert "₹" in md and " L)" in md                                        # INR with lakh
    assert md.count("](https://example.test/jobs/") == 5                    # 5 evidence links
    assert "> ⚠️" in md                                                     # template narrative caveat


def test_widened_line_under_title():
    from scout.schemas import SearchPlan

    plan = SearchPlan(title_variants=["DevOps Engineer"], location="Karnataka", date_range=90, target_postings=60,
                      country="in", broaden_level=2, widened_from="Hubballi")
    st = brief_state(location="Hubballi", search_plan=plan, broaden_attempts=2)
    md = render_markdown(st["market_brief"])
    assert "⚠️ Searched: Karnataka (widened from Hubballi)" in md.split("## Hiring outlook")[0]


# ---- UT-REN-02: empty data -------------------------------------------------------------------------
def test_empty_data_rendering():
    st = brief_state(n_rel=0)
    md = render_markdown(st["market_brief"])
    assert md.count("Not enough data (n = 0)") >= 6
    assert "Median pay: Not enough data (n = 0)" in md
    assert "Thin data" in md and "Hard to fill" in md
    insights = md.split("## Insights")[1].split("## Recommendations")[0]
    figures = [ln for ln in insights.splitlines() if ln.startswith("- ")]
    assert figures and all(ln == "- Not enough data (n = 0)" for ln in figures)   # never a 0 posing as data
    assert "No postings to link." in md


# ---- number formatting -------------------------------------------------------------------------------
def test_money_formatting():
    assert group_indian(1250000) == "12,50,000" and group_indian(999) == "999" and group_indian(100000) == "1,00,000"
    assert round_thousand(1500) == 2000 and round_thousand(1499) == 1000
    assert format_money(1249600, "INR") == "₹12,50,000 (12.5 L)"
    assert format_money(1000000, "INR") == "₹10,00,000 (10 L)"
    assert format_money(95400, "USD") == "$95,000 USD"
    assert format_money(45500, "GBP") == "£46,000 GBP"


# ---- N13 export ------------------------------------------------------------------------------------
def test_export_writes_four_utf8_files():
    st = brief_state()
    st["questions_and_answers"] = [QAPair(question="Which city?", answer="Bengaluru ₹", answered=True,
                                          question_id="q1")]
    out = render_export(st)
    assert out["execution_status"] == "completed_with_warnings"          # template narrative warning
    paths = {k: Path(v) for k, v in out["export_paths"].items()}
    assert set(paths) == {"json", "md", "transcript", "evidence", "pdf"}
    assert paths["pdf"].read_bytes().startswith(b"%PDF")
    folder = Path(get_settings().scout_output_dir) / "t-1"
    assert all(p.parent == folder and p.exists() for p in paths.values())
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert paths["md"].read_text(encoding="utf-8").startswith("# Talent market brief")
    assert "Bengaluru ₹" in paths["transcript"].read_text(encoding="utf-8")
    rows = list(csv.reader(paths["evidence"].open(encoding="utf-8")))
    assert rows[0] == ["id", "title", "company", "created", "url"] and len(rows) == 31
    assert "Synthetic posting" not in paths["evidence"].read_text(encoding="utf-8")   # no snippets (R21)


def test_transcript_without_questions_and_clean_status():
    st = brief_state(narrative=good())
    st["warnings"] = []
    st["market_brief"] = st["market_brief"].model_copy(
        update={"run_notes": st["market_brief"].run_notes.model_copy(update={"warnings": []})})
    out = render_export(st)
    assert out["execution_status"] == "completed"
    assert "No clarifying questions were needed" in Path(out["export_paths"]["transcript"]).read_text(encoding="utf-8")


# ---- UT-REN-03: export failure handled -----------------------------------------------------------------
def test_export_failure_keeps_brief_and_records_error():
    st = brief_state(narrative=good())
    out_dir = Path(get_settings().scout_output_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_dir.write_text("not a directory", encoding="utf-8")               # mkdir under a file fails
    out = render_export(st)
    assert out["execution_status"] == "completed_with_warnings"
    assert out["export_paths"] == {}
    assert out["errors"][0].code == "EXPORT_FAILED"
    assert "market_brief" not in out                                        # the brief stays in state


def test_no_brief_means_failed():
    out = render_export({"thread_id": "t"})
    assert out["execution_status"] == "failed" and out["errors"][0].code == "NO_BRIEF"


# ---- progress ------------------------------------------------------------------------------------
def test_emit_is_a_noop_outside_a_graph():
    emit("anything", message="hello")


def test_format_event():
    assert format_event(("custom", {"event": "aggregate", "message": "Computing"})) == "· Computing"
    assert format_event(("updates", {"join_batches": {"screened_count": 40, "relevant_count": 31}})) == \
        "✓ Screened 40 postings: 31 relevant"
    assert format_event(("updates", {"__interrupt__": ()})) is None
    assert format_event(("updates", {"screen_batch": {"batch_results": {}}})) is None
    assert format_event(("updates", {"clarify": None})) == "✓ Clarification: recorded"
    assert format_event(("messages", "x")) is None


# ---- CLI (fake graph: one pause, then a finished run) ---------------------------------------------
class FakeGraph:
    def __init__(self, final: dict[str, Any], interrupt: dict[str, Any] | None) -> None:
        self.final, self.pending = final, interrupt
        self.inputs: list[Any] = []

    def stream(self, payload: Any, config: dict, stream_mode: Any = None):
        self.inputs.append(payload)
        yield ("updates", {"intake": {"role": "Engineer", "location": "Texas"}})

    def get_state(self, config: dict):
        if self.pending is not None and len(self.inputs) == 1:
            return SimpleNamespace(interrupts=[SimpleNamespace(value=self.pending)], values={})
        return SimpleNamespace(interrupts=[], values=self.final)


def _interrupt() -> dict[str, Any]:
    return {"kind": "clarification", "thread_id": "x", "nonce": "x:clarify:0", "attempt": 1,
            "request_echo": {"role": "Engineer", "location": "Texas"},
            "questions": [{"id": "q1", "text": "Which kind of engineer?", "reason_code": "R-T1",
                           "options": ["software", "civil"], "default_assumption": "software engineer"},
                          {"id": "q2", "text": "Which city?", "reason_code": "R-L1",
                           "default_assumption": "all of Texas"}]}


def test_cli_scripted_answers_resume_and_exit_codes(capsys: pytest.CaptureFixture[str]):
    st = brief_state(narrative=good())
    final = {"execution_status": "completed", "market_brief": st["market_brief"],
             "export_paths": {"md": "out/brief.md"}}
    g = FakeGraph(final, _interrupt())
    code = cli.run("Engineer, Texas", answers={"q1": "software", "q3": "ignored"}, graph=g)
    assert code == 0
    resume = g.inputs[1].resume
    assert resume["action"] == "answer" and resume["answers"] == {"q1": "software"}
    assert resume["nonce"] == "x:clarify:0"
    printed = capsys.readouterr().out
    assert "Hiring outlook:" in printed and "out/brief.md" in printed

    failed = FakeGraph({"execution_status": "stopped_unsupported_market", "errors": []}, None)
    assert cli.run("Recruiter, Dubai", graph=failed) == 1


def test_cli_interactive_defaults_skip_cancel():
    from scout.schemas import ClarificationInterrupt

    intr = ClarificationInterrupt.model_validate(_interrupt())
    answers = iter(["civil", ""])
    r = cli.ask_interactive(intr, read=lambda _: next(answers))
    assert r.action == "answer" and r.answers == {"q1": "civil"}
    assert cli.ask_interactive(intr, read=lambda _: "/skip").action == "skip"
    assert cli.ask_interactive(intr, read=lambda _: "/cancel").action == "cancel"
    too_long = iter(["x" * 400, "ok", ""])
    assert cli.ask_interactive(intr, read=lambda _: next(too_long)).answers == {"q1": "ok"}


def test_cli_rejects_empty_request():
    assert cli.main(["run", "   "]) == 1
    assert cli.main(["run", "Data Analyst", "--answers", "[1,2]"]) == 1


def test_cli_review_plan_flag_and_scripted_plan_edits():
    st = brief_state(narrative=good())
    final = {"execution_status": "completed", "market_brief": st["market_brief"], "export_paths": {}}
    plan_intr = {**_interrupt(), "kind": "plan_review", "nonce": "x:plan:1",
                 "questions": [{"id": "q1", "text": "Job titles to search: Software Engineer. Edit?",
                                "reason_code": "PLAN_TITLES", "default_assumption": "Keep these titles"}]}
    g = FakeGraph(final, plan_intr)
    code = cli.run("Engineer, Texas", answers={"q1": "civil", "plan": {"q1": "Backend Engineer"}},
                   graph=g, review_plan=True)
    assert code == 0
    assert g.inputs[0]["review_plan"] is True
    assert g.inputs[1].resume["answers"] == {"q1": "Backend Engineer"}   # the clarification q1 never leaks in
    g2 = FakeGraph(final, plan_intr)
    cli.run("Engineer, Texas", answers={"q1": "civil"}, graph=g2, review_plan=True)
    assert g2.inputs[1].resume["action"] == "skip"                       # no plan edits -> approve as planned

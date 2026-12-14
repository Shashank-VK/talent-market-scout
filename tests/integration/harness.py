"""Integration harness: a scripted fake model for every node and a fake job source.

ScenarioLLM answers by schema (structured nodes) and plays a simple, rule-following fetch agent
(tool-bound calls): it reads the latest pass message's plan JSON and issues up to `calls_per_pass`
calls, one per turn (variant k page 1, then page 2 of variant 1 ...). Screening labels every pid as
relevant unless `label_fn` says otherwise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Callable

from fakes import FROZEN_NOW, tool_call_msg
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from scout.schemas import (
    BatchLabels,
    BriefNarrative,
    ClarificationCheck,
    GateReply,
    GateVerdict,
    IntakeParse,
    PlanDraft,
    Posting,
    PostingLabel,
    ResolvedRequest,
)
from scout.tools.sources import SourceQuery, SourceResult, data_source_for

PID_RE = re.compile(r'<posting_data id="(P\d+)">')


def _last_pass_plan(messages: list[Any]) -> tuple[dict | None, int]:
    """Plan JSON from the latest pass message, and how many tool results followed it."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and "Plan: {" in str(m.content):
            plan = json.loads(str(m.content).split("Plan: ", 1)[1].split("\n", 1)[0])
            done = sum(1 for x in messages[i + 1:] if isinstance(x, ToolMessage))
            return plan, done
    return None, 0


@dataclass
class ScenarioLLM:
    gate: GateVerdict | Callable[[list], Any] | None = None        # default: kind="hiring"
    gate_reply: GateReply | Callable[[list], Any] | None = None
    intake: IntakeParse | Callable[[list], Any] | None = None
    check: ClarificationCheck | Callable[[list], Any] = field(
        default_factory=lambda: ClarificationCheck(needs_clarification=False))
    resolved: ResolvedRequest | Callable[[list], Any] | None = None
    plan: PlanDraft | Callable[[list], Any] | None = None
    narrative: BriefNarrative | Callable[[list], Any] | None = None
    label_fn: Callable[[str, str], PostingLabel] | None = None   # (pid, posting text) -> label
    calls_per_pass: int = 3
    fetch_fn: Callable[[list], AIMessage] | None = None
    model_name: str = "fake-muse"
    calls: list[str] = field(default_factory=list)
    _n: int = 0

    # ---- structured -------------------------------------------------------------
    def with_structured_output(self, schema: type[BaseModel], **kw: Any) -> RunnableLambda:
        include_raw = kw.get("include_raw", False)

        def run(messages: Any) -> Any:
            self.calls.append(schema.__name__)
            value = self._structured(schema, messages)
            if isinstance(value, Exception):
                raise value
            parsed = value if isinstance(value, schema) else schema.model_validate(value)
            return {"raw": AIMessage(content=""), "parsed": parsed, "parsing_error": None} if include_raw else parsed

        return RunnableLambda(run)

    def _structured(self, schema: type[BaseModel], messages: list) -> Any:
        def pick(v: Any, default: Any) -> Any:
            if v is None:
                return default
            return v(messages) if callable(v) and not isinstance(v, BaseModel) else v

        if schema is GateVerdict:
            return pick(self.gate, GateVerdict(kind="hiring", reason="scripted default"))
        if schema is GateReply:
            return pick(self.gate_reply, GateReply(
                reply="I only research hiring markets for one job role in one location, so I can't help with "
                      "that. Try \"Data Analyst, Bangalore\" or \"Nurse, Manchester\"."))
        if schema is IntakeParse:
            return pick(self.intake, IntakeParse(role="Data Analyst", location="Bangalore", country="in"))
        if schema is ClarificationCheck:
            return pick(self.check, None)
        if schema is ResolvedRequest:
            return pick(self.resolved, RuntimeError("no resolved scripted"))
        if schema is PlanDraft:
            return pick(self.plan, PlanDraft(title_variants=["Data Analyst"]))
        if schema is BatchLabels:
            text = str(messages[-1].content)
            blocks = re.split(r'(?=<posting_data id=")', text)
            labels = []
            for b in blocks:
                m = PID_RE.match(b)
                if not m:
                    continue
                pid = m.group(1)
                labels.append(self.label_fn(pid, b) if self.label_fn else PostingLabel(
                    pid=pid, relevance="relevant", skills=["SQL", "Python", "Power BI"], seniority="mid",
                    work_mode="onsite"))
            return BatchLabels(labels=labels)
        if schema is BriefNarrative:
            return pick(self.narrative, BriefNarrative(
                summary="Demand for this role is steady across many employers. Pay data is summarised below.",
                statements={}, outlook_reason="Based on the observed employer competition.",
                recommendation_rationale="The title and skills reflect the most common postings."))
        raise AssertionError(f"unscripted schema {schema}")

    # ---- tool-bound chat ----------------------------------------------------------
    def bind_tools(self, tools: list, **kw: Any) -> "ScenarioLLM":
        self.bind_kwargs = kw
        return self

    def invoke(self, messages: list, *a: Any, **kw: Any) -> AIMessage:
        self.calls.append("fetch")
        if self.fetch_fn:
            return self.fetch_fn(messages)
        plan, done = _last_pass_plan(messages)
        if plan is None or done >= self.calls_per_pass:
            return AIMessage(content="Done searching.")
        variants = plan["title_variants"]
        title = variants[done % len(variants)]
        page = 1 + done // len(variants)
        self._n += 1
        args = dict(title=title, country=plan["country"], page=page, max_days_old=plan["date_range"],
                    title_only=plan["title_only"])
        if plan.get("location"):
            args["where"] = plan["location"]
        return tool_call_msg(call_id=f"call_{self._n}", **args)


@dataclass
class FakeSource:
    """Deterministic postings. `per_call(query, pass_no) -> int` decides how many a call returns."""
    per_call: Callable[[SourceQuery, int], int] = lambda q, p: 30
    name: str = "jsearch"
    snippets_only: bool = False
    supported_countries: tuple[str, ...] = ("in", "us", "gb")
    city: str = "Bengaluru"
    region: str = "Karnataka"
    country_code: str = "IN"
    pay: Callable[[int], str | None] = lambda i: None
    error_code: str | None = None
    queries: list[SourceQuery] = field(default_factory=list)

    def search(self, query: SourceQuery, pass_no: int) -> SourceResult:
        self.queries.append(query)
        if self.error_code:
            return SourceResult(ok=False, error_code=self.error_code, http_attempts=1)
        n = self.per_call(query, pass_no)
        base = len(self.queries) * 1000
        posts = []
        for k in range(n):
            i = base + k
            where = query.where or self.region
            posts.append(Posting(
                id=f"j{i}", title=query.title, company=f"Employer {i}",
                location_display=f"{self.city}, {self.region}",
                location_area=[self.country_code, self.region, self.city if query.where else where],
                snippet=f"Synthetic posting {i} for {query.title}: SQL, Python, Power BI, stakeholder reporting.",
                pay_text=self.pay(i), created=FROZEN_NOW - timedelta(days=i % 25),
                url=f"https://example.test/{i}", source="fixture", fetched_pass=pass_no))
        return SourceResult(ok=True, postings=posts, total=None, has_more_pages=n >= 24, http_attempts=1)

    def data_source(self):
        return data_source_for(self.name)

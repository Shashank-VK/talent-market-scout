"""The LangGraph topology (PRD §3.2): 15 nodes, 8 routing functions.

START → gate_request ─┬─ END (greeting / off-topic: short reply, stopped_not_a_job)
                      └─ intake → assess_request ─┬─ clarify ↺ assess_request   (interrupt #1, ≤ 2 pauses)
                                                  ├─ END (cancelled / not a job / unsupported market / failed)
                                                  └─ plan_search → review_plan (opt-in pause) → fetch_agent ⇄ tools
fetch_agent → dedupe ─Send×k→ screen_batch → join_batches ─┬─ broaden_search → fetch_agent (≤ 2)
                                                           ├─ aggregate → write_brief → render_export → END
                                                           └─ END (failed: nothing fetched)
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.constants import MAX_CONCURRENCY
from scout.nodes.aggregate import aggregate
from scout.nodes.assess import assess_request
from scout.nodes.clarify import clarify
from scout.nodes.dedupe import dedupe_node
from scout.nodes.fetch import fetch_agent, make_tool_node
from scout.nodes.gate import gate_request
from scout.nodes.intake import intake
from scout.nodes.plan import broaden_search, plan_search, review_plan
from scout.nodes.render import render_export
from scout.nodes.screen import dispatch_batches, join_batches, screen_batch
from scout.nodes.write import write_brief
from scout.routing import (
    route_after_assess,
    route_after_broaden,
    route_after_clarify,
    route_after_fetch,
    route_after_fetch_agent,
    route_after_gate,
    route_after_review,
)
import scout.schemas as _schemas
from scout.schemas import BatchInput
from scout.state import ScoutState


def make_serde() -> JsonPlusSerializer:
    """Allow-list our own Pydantic state models for checkpoint (de)serialisation."""
    from pydantic import BaseModel

    names = [n for n, o in vars(_schemas).items()
             if isinstance(o, type) and issubclass(o, BaseModel) and o.__module__ == _schemas.__name__]
    return JsonPlusSerializer(allowed_msgpack_modules=[("scout.schemas", n) for n in names])


def build_graph(checkpointer: Any | None = None, store: Any | None = None):
    """Compile the graph. `InMemorySaver` by default (ADR-06); swap in a persistent saver here."""
    g = StateGraph(ScoutState)

    g.add_node("gate_request", gate_request)
    g.add_node("intake", intake)
    g.add_node("assess_request", assess_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)
    g.add_node("fetch_agent", fetch_agent)
    g.add_node("tools", make_tool_node())
    g.add_node("dedupe", dedupe_node)
    # Send payload is a BatchInput, not the graph state (private per-worker input).
    g.add_node("screen_batch", screen_batch, input_schema=BatchInput)
    g.add_node("join_batches", join_batches)
    g.add_node("broaden_search", broaden_search)
    g.add_node("aggregate", aggregate)
    g.add_node("write_brief", write_brief)
    g.add_node("render_export", render_export)

    g.add_edge(START, "gate_request")
    g.add_conditional_edges("gate_request", route_after_gate, ["intake", END])
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess, ["clarify", "plan_search", END])
    g.add_conditional_edges("clarify", route_after_clarify, ["assess_request", END])
    g.add_edge("plan_search", "review_plan")
    g.add_conditional_edges("review_plan", route_after_review, ["fetch_agent", END])
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "dedupe"])
    g.add_edge("tools", "fetch_agent")
    g.add_conditional_edges("dedupe", dispatch_batches, ["screen_batch", "join_batches"])
    g.add_edge("screen_batch", "join_batches")
    g.add_conditional_edges("join_batches", route_after_fetch, ["aggregate", "broaden_search", END])
    g.add_conditional_edges("broaden_search", route_after_broaden, ["fetch_agent", "aggregate", END])
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "render_export")
    g.add_edge("render_export", END)

    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver(serde=make_serde()), store=store)


def run_config(thread_id: str, **extra: Any) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, **extra}, "max_concurrency": MAX_CONCURRENCY,
            "recursion_limit": 100}

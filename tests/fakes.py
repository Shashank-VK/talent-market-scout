"""Offline fakes shared by every test (no network, no keys).

FakeLLM: a scripted chat model.
  - `responses` is a list consumed in order by BOTH `.invoke()` (plain / tool-bound calls) and
    `.with_structured_output(schema).invoke()`.
  - Items may be: a Pydantic object or dict (structured output), an AIMessage (plain/tool call),
    a str (plain text), an Exception instance (raised), or a callable(messages) -> any of these.
  - `calls` records the messages of every call; `bound_tools` / `bind_kwargs` record bind_tools.

make_factory(...) builds a model factory for `scout.llm.set_model_factory`, keyed by
(role, node, fallback) with "*" wildcards.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from scout.schemas import Posting, PostingLabel

FROZEN_NOW = datetime(2026, 12, 15, 9, 0, 0, tzinfo=timezone.utc)


class FakeLLM:
    def __init__(self, responses: Iterable[Any] | None = None, name: str = "fake-model") -> None:
        self.responses = list(responses or [])
        self.model_name = name
        self.calls: list[list[BaseMessage]] = []
        self.bound_tools: list[Any] = []
        self.bind_kwargs: dict[str, Any] = {}
        self.structured_schemas: list[type] = []

    # -- helpers -------------------------------------------------------------
    def _next(self, messages: list[BaseMessage]) -> Any:
        self.calls.append(list(messages))
        if not self.responses:
            raise RuntimeError(f"FakeLLM {self.model_name}: no scripted response left")
        item = self.responses.pop(0)
        if callable(item) and not isinstance(item, (BaseModel, BaseMessage)):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        return item

    # -- chat-model surface ---------------------------------------------------
    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
        item = self._next(messages if isinstance(messages, list) else [messages])
        if isinstance(item, AIMessage):
            return item
        if isinstance(item, str):
            return AIMessage(content=item)
        if isinstance(item, BaseModel):
            return AIMessage(content=item.model_dump_json())
        return AIMessage(content=str(item))

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "FakeLLM":
        self.bound_tools = list(tools)
        self.bind_kwargs = kwargs
        return self

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> RunnableLambda:
        self.structured_schemas.append(schema)
        include_raw = kwargs.get("include_raw", False)

        def run(messages: Any) -> Any:
            item = self._next(messages if isinstance(messages, list) else [messages])
            try:
                parsed = item if isinstance(item, schema) else schema.model_validate(
                    item.model_dump() if isinstance(item, BaseModel) else item)
                err = None
            except Exception as e:  # noqa: BLE001
                if not include_raw:
                    raise
                parsed, err = None, e
            if include_raw:
                return {"raw": AIMessage(content=""), "parsed": parsed, "parsing_error": err}
            return parsed

        return RunnableLambda(run)


def tool_call_msg(name: str = "search_jobs", call_id: str = "call_1", **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def make_factory(models: dict[tuple[str, str, bool], FakeLLM], default: FakeLLM | None = None
                 ) -> Callable[[str, str, bool], FakeLLM]:
    """Lookup order: (role,node,fb) -> (role,'*',fb) -> ('*',node,fb) -> ('*','*',fb) -> default."""

    def factory(role: str, node: str, fallback: bool) -> FakeLLM:
        for key in ((role, node, fallback), (role, "*", fallback), ("*", node, fallback), ("*", "*", fallback)):
            if key in models:
                return models[key]
        if default is None:
            raise RuntimeError(f"no fake model for {(role, node, fallback)}")
        return default

    return factory


# ---- data factories -----------------------------------------------------------
def make_posting(i: int | str = 1, **kw: Any) -> Posting:
    pid = str(i)
    base: dict[str, Any] = dict(
        id=f"job-{pid}", title="Data Analyst", company=f"Company {pid}",
        location_display="Bengaluru, Karnataka", location_area=["IN", "Karnataka", "Bengaluru"],
        snippet=f"Synthetic posting {pid}: SQL, Python and Power BI for reporting.",
        created=FROZEN_NOW, url=f"https://example.test/jobs/{pid}", source="fixture",
        query_key="in|data analyst|bangalore|1|60|1", fetched_pass=1,
    )
    base.update(kw)
    return Posting(**base)


def make_label(pid: str = "P01", **kw: Any) -> PostingLabel:
    base: dict[str, Any] = dict(pid=pid, relevance="relevant", relevance_reason="matches role",
                                skills=["SQL", "Python"], seniority="mid", work_mode="onsite",
                                is_agency=False, pay_period="unspecified")
    base.update(kw)
    return PostingLabel(**base)

"""Multi-provider model factory and the `call_structured` ladder (PRD §4.2, ADR-03/04).

Nodes only call `get_llm(role, node)` and `call_structured(...)`; provider details stay here.

Probe findings (research/26): on the Meta Model API `json_schema` structured output works,
`function_calling` 400s (forced tool_choice), `parallel_tool_calls=False` is honoured, and the
Responses API replays encrypted reasoning across tool-loop turns.

Tests swap the factory with `set_model_factory(fn)`; fn(role, node, fallback) -> chat model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from scout.constants import EFFORT, MAX_TOKENS
from scout.settings import Settings, get_settings

log = logging.getLogger(__name__)

Role = Literal["reasoning", "fast"]
T = TypeVar("T", bound=BaseModel)

# Capability table (ADR-03 rev 4.1). json_schema is the structured method everywhere.
CAPS: dict[str, dict[str, Any]] = {
    "meta": {"base_url": None, "responses": True, "effort": True, "parallel_flag": True},
    "openai": {"base_url": None, "responses": True, "effort": "reasoning-models", "parallel_flag": True},
    "gemini": {"base_url": None, "responses": False, "effort": False, "parallel_flag": False},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "responses": False, "effort": False,
                   "parallel_flag": True},
    "anthropic": {"base_url": None, "responses": False, "effort": False, "parallel_flag": True},
}
# Defaults used only for a cross-provider fallback (SCOUT_FALLBACK_PROVIDER).
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "meta": ("muse-spark-1.3", "muse-ember-1.1"),
    "anthropic": ("claude-sonnet-5-5", "claude-haiku-5-5"),
    "openai": ("gpt-5-mini", "gpt-5-nano"),
    "gemini": ("gemini-2.5-flash", "gemini-2.5-flash-lite"),
    "openrouter": ("meta-llama/llama-4-maverick", "meta-llama/llama-4-scout"),
}


class StructuredOutputFailed(Exception):
    """Raised when the primary (twice) and the fallback model all fail validation."""


class LLMUnavailable(Exception):
    """No key configured for the selected provider."""


@dataclass
class StructuredResult:
    value: Any
    model: str
    fallback_used: bool = False
    attempts: int = 1
    errors: list[str] = field(default_factory=list)


ModelFactory = Callable[[Role, str, bool], BaseChatModel]
_factory_override: ModelFactory | None = None


def set_model_factory(fn: ModelFactory | None) -> None:
    """Test hook: route every get_llm call through `fn`. Pass None to restore."""
    global _factory_override
    _factory_override = fn


def _effort_ok(provider: str, model: str) -> bool:
    cap = CAPS[provider]["effort"]
    if cap == "reasoning-models":
        return model.startswith(("o", "gpt-5"))
    return bool(cap)


FAIL_FAST_NODES = frozenset({"gate_request"})


def build_model(provider: str, model: str, node: str, settings: Settings) -> BaseChatModel:
    key = settings.key_for(provider)
    if key is None or not key.get_secret_value():
        raise LLMUnavailable(f"No API key configured for provider '{provider}'")
    max_tokens = MAX_TOKENS.get(node, 4000)
    effort = EFFORT.get(node, "low")
    # The gate fails open, so it must never hold a run up: short timeout, no SDK retries.
    timeout, retries = (15, 0) if node in FAIL_FAST_NODES else (120, 2)
    if provider == "gemini":
        # Native Google integration preserves Gemini 3 thought signatures across tool turns.
        # The OpenAI-compatible path drops them, so the turn after a tool result returns HTTP 400.
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=key.get_secret_value(),
                                      max_output_tokens=max_tokens, max_retries=retries,
                                      timeout=timeout)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, api_key=key.get_secret_value(), max_tokens=max_tokens,
                             max_retries=retries, timeout=timeout)
    from langchain_openai import ChatOpenAI

    caps = CAPS[provider]
    kw: dict[str, Any] = dict(model=model, api_key=key.get_secret_value(), max_tokens=max_tokens,
                              max_retries=retries, timeout=timeout)
    base_url = settings.scout_meta_base_url if provider == "meta" else caps["base_url"]
    if base_url:
        kw["base_url"] = base_url
    if caps["responses"]:
        kw.update(use_responses_api=True, include=["reasoning.encrypted_content"], store=False)
    if _effort_ok(provider, model):
        kw["reasoning_effort"] = effort
    return ChatOpenAI(**kw)


def _pick(role: Role, fallback: bool, settings: Settings) -> tuple[str, str]:
    provider = settings.scout_llm_provider
    reasoning, fast = settings.scout_model_reasoning, settings.scout_model_fast
    if not fallback:
        return provider, reasoning if role == "reasoning" else fast
    fb = settings.scout_fallback_provider
    if fb and fb != provider and settings.key_for(fb) is not None:
        r, f = DEFAULT_MODELS[fb]
        return fb, r if role == "reasoning" else f
    if settings.scout_model_fallback:            # one named fallback model for both roles
        return provider, settings.scout_model_fallback
    # same provider: each model is the other's fallback
    return provider, fast if role == "reasoning" else reasoning


def get_llm(role: Role, node: str, *, fallback: bool = False) -> BaseChatModel:
    if _factory_override is not None:
        return _factory_override(role, node, fallback)
    s = get_settings()
    provider, model = _pick(role, fallback, s)
    return build_model(provider, model, node, s)


def model_name(llm: Any) -> str:
    for attr in ("model_name", "model", "model_id"):
        v = getattr(llm, attr, None)
        if isinstance(v, str) and v:
            return v
    return type(llm).__name__


def parallel_flag_supported(role: Role = "reasoning") -> bool:
    if _factory_override is not None:
        return True
    return bool(CAPS[get_settings().scout_llm_provider]["parallel_flag"])


def _truncated(raw: Any) -> bool:
    md = getattr(raw, "response_metadata", {}) or {}
    reason = md.get("finish_reason") or md.get("stop_reason") or ""
    status = md.get("status") or ""
    return reason in ("length", "max_tokens") or status == "incomplete"


_GEMINI_SCHEMA_DROP = frozenset({
    "title", "default", "maxLength", "minLength", "maxItems", "minItems",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "pattern", "format",
})


def _gemini_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Inline refs and strip constraints Gemini rejects as too many serving states.

    Pydantic still validates the returned value against the original schema, so length and
    range rules remain enforced after generation.
    """
    root = schema.model_json_schema()
    defs = root.get("$defs") or {}

    def clean(node: Any) -> Any:
        if isinstance(node, list):
            return [clean(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref = str(node["$ref"]).rsplit("/", 1)[-1]
            return clean(defs[ref])
        out = {k: clean(v) for k, v in node.items()
               if k not in _GEMINI_SCHEMA_DROP and k != "$defs"}
        hints = []
        if "maxItems" in node:
            hints.append(f"at most {node['maxItems']} items")
        if "minItems" in node:
            hints.append(f"at least {node['minItems']} items")
        if "maxLength" in node:
            hints.append(f"at most {node['maxLength']} characters")
        if hints:
            out["description"] = "; ".join(filter(None, [str(out.get("description") or ""), *hints]))
        if out.get("type") == "object" and isinstance(out.get("properties"), dict):
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    return clean(root)


def _attempt(llm: BaseChatModel, schema: type[T], messages: list[BaseMessage],
             provider: str | None = None) -> T:
    wire_schema: Any = _gemini_schema(schema) if provider == "gemini" else schema
    runnable = llm.with_structured_output(wire_schema, method="json_schema", include_raw=True)
    out = runnable.invoke(messages)
    if isinstance(out, dict) and "parsed" in out:
        raw, parsed, err = out.get("raw"), out.get("parsed"), out.get("parsing_error")
        if raw is not None and _truncated(raw):
            raise ValueError("response stopped at max_tokens")
        if err is not None:
            raise ValueError(str(err))
        if parsed is None:
            raise ValueError("no structured output returned")
        out = parsed
    if isinstance(out, schema):
        return out
    if isinstance(out, BaseModel):
        return schema.model_validate(out.model_dump())
    return schema.model_validate(out)


_SECRETISH = re.compile(
    r"(?:Bearer\s+|api[_-]?key\s*[:=]\s*)[^\s,;]+|"
    r"\b(?:AQ\.|AIza|sk-|sk-ant-)[A-Za-z0-9_\-\.]{12,}",
    re.IGNORECASE,
)


def log_model_failure(node: str, detail: str) -> None:
    """One line in the server log when the AI can't be used; long key-like strings are hidden."""
    log.warning("model call failed in %s: %s", node, _SECRETISH.sub("[hidden]", detail)[:600])


def call_structured(
    schema: type[T],
    messages: list[BaseMessage],
    *,
    node: str,
    role: Role = "reasoning",
) -> StructuredResult:
    """Primary -> one retry with the error appended -> fallback model -> StructuredOutputFailed.

    Network errors (429/5xx/timeout) are retried by the SDK (max_retries=2) and don't use the ladder;
    if they persist they are treated like a failed attempt so the fallback gets its chance.
    """
    errors: list[str] = []
    settings = get_settings()
    primary_provider = None if _factory_override is not None else _pick(role, False, settings)[0]
    fallback_provider = None if _factory_override is not None else _pick(role, True, settings)[0]
    primary = get_llm(role, node)
    msgs = list(messages)
    for i in range(2):
        try:
            return StructuredResult(_attempt(primary, schema, msgs, primary_provider), model_name(primary), False, i + 1, errors)
        except (ValidationError, ValueError, TypeError) as e:
            errors.append(f"primary#{i + 1}: {str(e)[:300]}")
            msgs = msgs + [HumanMessage(
                f"Your previous output was invalid: {str(e)[:500]}\nReturn output that matches the schema exactly.")]
        except Exception as e:  # noqa: BLE001 - provider/network error after SDK retries
            errors.append(f"primary#{i + 1}: {type(e).__name__}: {str(e)[:200]}")
            break
    try:
        fb = get_llm(role, node, fallback=True)
        return StructuredResult(_attempt(fb, schema, list(messages), fallback_provider), model_name(fb), True, 3, errors)
    except Exception as e:  # noqa: BLE001
        errors.append(f"fallback: {type(e).__name__}: {str(e)[:300]}")
    log_model_failure(node, "; ".join(errors))
    raise StructuredOutputFailed("; ".join(errors))

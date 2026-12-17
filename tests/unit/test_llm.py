

def test_gate_model_fails_fast_other_nodes_do_not(monkeypatch):
    """The gate lets the request through on any error, so it gets a short timeout and no retries."""
    from scout.llm import build_model
    from scout.settings import get_settings

    s = get_settings()
    gate = build_model(s.scout_llm_provider, s.scout_model_fast, "gate_request", s)
    other = build_model(s.scout_llm_provider, s.scout_model_fast, "screen", s)
    assert (gate.request_timeout, gate.max_retries) == (15, 0)
    assert (other.request_timeout, other.max_retries) == (120, 2)


def test_named_fallback_model_used_for_both_roles():
    from scout.llm import _pick
    from scout.settings import Settings
    s = Settings(_env_file=None, scout_llm_provider="meta", scout_model_reasoning="muse-spark-1.3-contributor",
                 scout_model_fast="muse-ember-1.1", scout_model_fallback="muse-ember-1.1")
    assert _pick("reasoning", True, s) == ("meta", "muse-ember-1.1")
    assert _pick("fast", True, s) == ("meta", "muse-ember-1.1")
    assert _pick("reasoning", False, s) == ("meta", "muse-spark-1.3-contributor")
    s2 = Settings(_env_file=None, scout_llm_provider="meta", scout_model_reasoning="a", scout_model_fast="b")
    assert _pick("fast", True, s2) == ("meta", "a")          # unset: the two models back each other up


def test_gemini_schema_strips_serving_constraints():
    from scout.llm import _gemini_schema
    from scout.schemas import BatchLabels

    schema = _gemini_schema(BatchLabels)
    text = str(schema)
    assert "$defs" not in text and "$ref" not in text
    assert "maxLength" not in text and "maxItems" not in text and "minItems" not in text
    label = schema["properties"]["labels"]["items"]
    assert label["required"] == list(label["properties"])
    assert "at most 25 items" in schema["properties"]["labels"]["description"]


def test_gemini_uses_native_integration_for_thought_signatures():
    from langchain_google_genai import ChatGoogleGenerativeAI

    from scout.llm import build_model
    from scout.settings import Settings

    settings = Settings(_env_file=None, scout_llm_provider="gemini", google_api_key="test-key")
    assert isinstance(build_model("gemini", "gemini-3.8-flash", "fetch", settings),
                      ChatGoogleGenerativeAI)


def test_model_failure_log_keeps_provider_message_but_hides_key(caplog):
    from scout.llm import log_model_failure

    log_model_failure("screen", "Error code: 400 schema too many states AQ.secretvalue123456")
    assert "schema too many states" in caplog.text
    assert "secretvalue" not in caplog.text

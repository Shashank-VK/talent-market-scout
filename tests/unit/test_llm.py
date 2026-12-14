

def test_gate_model_fails_fast_other_nodes_do_not(monkeypatch):
    """The gate lets the request through on any error, so it gets a short timeout and no retries."""
    from scout.llm import build_model
    from scout.settings import get_settings

    s = get_settings()
    gate = build_model(s.scout_llm_provider, s.scout_model_fast, "gate_request", s)
    other = build_model(s.scout_llm_provider, s.scout_model_fast, "screen", s)
    assert (gate.request_timeout, gate.max_retries) == (15, 0)
    assert (other.request_timeout, other.max_retries) == (120, 2)

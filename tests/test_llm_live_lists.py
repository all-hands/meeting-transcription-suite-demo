from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

httpx2 = pytest.importorskip("httpx2")


@pytest.fixture
def lists(monkeypatch):
    import openai
    import llm_widgets

    log = {"keys": [], "clients": []}
    flaky = {"failed": False}

    def handler(req):
        key = req.headers["authorization"].removeprefix("Bearer ")
        log["keys"].append(key)
        if key == "BAD" or (key == "FLAKY" and not flaky["failed"]):
            flaky["failed"] = flaky["failed"] or key == "FLAKY"
            return httpx2.Response(401, json={"error": {"message": "bad key"}})
        return httpx2.Response(200, json={"object": "list", "data": [
            {"id": f"model-of-{key}", "object": "model", "created": 0,
             "owned_by": "x"}]})

    orig = openai.OpenAI.__init__

    def init(self, *a, **k):
        log["clients"].append(dict(k))
        k["http_client"] = httpx2.Client(transport=httpx2.MockTransport(handler))
        orig(self, *a, **k)

    monkeypatch.setattr(openai.OpenAI, "__init__", init)
    for var in ("OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    llm_widgets._listed_ids.clear()
    yield log
    llm_widgets._listed_ids.clear()


def _picker_app():
    import streamlit as st
    import llm_widgets
    st.markdown("ids=" + repr(llm_widgets.live_model_ids("openai")))
    st.markdown("groq=" + repr(llm_widgets.live_backend_ids("groq")))


def _session(key: str | None = None, groq: str | None = None) -> tuple[list, list]:
    at = AppTest.from_function(_picker_app, default_timeout=30)
    if key is not None:
        at.session_state["openai_api_key"] = key
    if groq is not None:
        at.session_state["groq_api_key"] = groq
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    ids, groq_ids = (eval(m.value.split("=", 1)[1]) for m in at.markdown)
    return ids, groq_ids


def test_each_session_sees_only_its_own_keys_list(lists):
    assert _session("ALICE")[0] == ["model-of-ALICE"]
    assert _session()[0] == []
    assert _session("BOB")[0] == ["model-of-BOB"]
    assert _session("ALICE")[0] == ["model-of-ALICE"]
    assert lists["keys"] == ["ALICE", "BOB"]


def test_no_key_and_failures_are_not_cached(lists):
    assert _session()[0] == []
    assert _session("CAROL")[0] == ["model-of-CAROL"]
    assert _session("BAD")[0] == []
    assert _session("FLAKY")[0] == []
    assert _session("FLAKY")[0] == ["model-of-FLAKY"]


def test_list_clients_are_short_and_do_not_retry(lists):
    _session("ALICE", groq="GROQ")
    assert lists["clients"], "no list client was built"
    for client in lists["clients"]:
        assert client["timeout"] == 5 and client["max_retries"] == 0
    assert any(c.get("base_url") == "https://api.groq.com/openai/v1"
               for c in lists["clients"])
    assert "GROQ" in lists["keys"]


def test_the_cache_key_carries_a_fingerprint_not_the_key():
    import llm_widgets
    fp = llm_widgets._key_fingerprint("sk-secret-value")
    assert "secret" not in fp and len(fp) == 16
    assert fp == llm_widgets._key_fingerprint("sk-secret-value")
    assert fp != llm_widgets._key_fingerprint("sk-other")


def test_nameless_gemini_models_are_skipped(monkeypatch):
    pytest.importorskip("google.genai")
    from types import SimpleNamespace

    from google import genai
    import llm_widgets

    class _Client:
        def __init__(self, api_key=None, http_options=None):
            assert http_options.timeout == 5000
            assert http_options.retry_options.attempts == 1
            self.models = SimpleNamespace(list=lambda: [
                SimpleNamespace(name="models/gemini-x"), SimpleNamespace(name=None)])

    monkeypatch.setattr(genai, "Client", _Client)
    llm_widgets._listed_ids.clear()
    try:
        assert llm_widgets._live_ids("gemini", "gk") == ["gemini-x"]
    finally:
        llm_widgets._listed_ids.clear()

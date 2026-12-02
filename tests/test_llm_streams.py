from __future__ import annotations

import json
import sys

import pytest

from llm_streams import (STREAM_MAX_TOKENS, STREAM_TIMEOUT_S, TRUNCATION_MARKER,
                         stream_anthropic, stream_gemini,
                         stream_openai_compatible, stream_ollama)
from test_llm_provider_chat import httpx2
from test_llm_provider_chat import wire as _wire_fixture

wire = _wire_fixture


def _sse(events) -> bytes:
    return "".join(
        (f"event: {name}\n" if name else "") + f"data: {json.dumps(data)}\n\n"
        for name, data in events).encode()


def _anthropic_stream(stop: str, texts: list[str]):
    def handler(req, body):
        ev = [("message_start", {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "x",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0}}}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": ""}})]
        ev += [("content_block_delta", {"type": "content_block_delta", "index": 0,
                                        "delta": {"type": "text_delta", "text": t}})
               for t in texts]
        ev += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
               ("message_delta", {"type": "message_delta",
                                  "delta": {"stop_reason": stop, "stop_sequence": None},
                                  "usage": {"output_tokens": 2}}),
               ("message_stop", {"type": "message_stop"})]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_sse(ev))
    return handler


def _openai_stream(finish: str, texts: list[str], status: int = 200):
    def handler(req, body):
        if status != 200:
            return httpx2.Response(status, json={"error": {
                "message": "bad key", "type": "invalid_request_error"}})

        def chunk(content, reason):
            return {"id": "c", "object": "chat.completion.chunk", "created": 0,
                    "model": "x", "choices": [{
                        "index": 0, "finish_reason": reason,
                        "delta": {"content": content} if content else {}}]}
        events = [(None, chunk(t, None)) for t in texts] + [(None, chunk(None, finish))]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_sse(events) + b"data: [DONE]\n\n")
    return handler


def _gemini_stream(finish: str, texts: list[str]):
    def handler(req, body):
        events = [(None, {"candidates": [{
            "content": {"role": "model", "parts": [{"text": t}]},
            **({"finishReason": finish} if i == len(texts) - 1 else {})}]})
            for i, t in enumerate(texts)]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_sse(events))
    return handler


def test_anthropic_streams_deltas_and_honours_end_turn(wire):
    pytest.importorskip("anthropic")
    wire.handler = _anthropic_stream("end_turn", ["Hello ", "world"])
    out = list(stream_anthropic("claude-haiku-5-5", "p", "t", "sk-test"))
    assert out == ["Hello ", "world"]
    url, headers, body = wire.requests[0]
    assert url.endswith("/v1/messages") and body["stream"] is True
    assert body["max_tokens"] == STREAM_MAX_TOKENS
    assert headers["authorization"] == "Bearer sk-test"
    assert wire.clients[0]["timeout"] == STREAM_TIMEOUT_S


@pytest.mark.parametrize("stop", ["max_tokens", "model_context_window_exceeded"])
def test_anthropic_appends_marker_on_a_truncation_stop(wire, stop):
    pytest.importorskip("anthropic")
    wire.handler = _anthropic_stream(stop, ["partial"])
    assert list(stream_anthropic("m", "p", "t", "k")) == ["partial", TRUNCATION_MARKER]


def test_anthropic_absent_sdk_raises_pip_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(RuntimeError, match="pip install anthropic"):
        list(stream_anthropic("m", "p", "t", "k"))


def test_openai_compatible_yields_deltas_and_sends_the_cap(wire):
    wire.handler = _openai_stream("stop", ["a", "b"])
    out = list(stream_openai_compatible(
        "https://api.groq.com/openai/v1", "gpt-oss-20b", "p", "t", "gk"))
    assert out == ["a", "b"]
    url, headers, body = wire.requests[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["authorization"] == "Bearer gk"
    assert body["max_tokens"] == STREAM_MAX_TOKENS and body["stream"] is True
    assert wire.clients[0]["timeout"] == STREAM_TIMEOUT_S


def test_openai_compatible_appends_marker_on_length(wire):
    wire.handler = _openai_stream("length", ["x"])
    out = list(stream_openai_compatible("https://api.mistral.ai/v1",
                                        "m", "p", "t", "k"))
    assert out == ["x", TRUNCATION_MARKER]


def test_openai_compatible_auth_error_raises(wire, monkeypatch):
    import openai
    wire.handler = _openai_stream("stop", [], status=401)
    with pytest.raises(openai.AuthenticationError):
        list(stream_openai_compatible("https://api.mistral.ai/v1",
                                      "m", "p", "t", "bad"))


def test_gemini_streams_text_and_appends_marker_on_max_tokens(wire, monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    wire.handler = _gemini_stream("MAX_TOKENS", ["Hi ", "there"])
    out = list(stream_gemini("gemini-flash-latest", "p", "t", "gk"))
    assert out == ["Hi ", "there", TRUNCATION_MARKER]
    url, headers, body = wire.requests[0]
    assert ":streamGenerateContent" in url and headers["x-goog-api-key"] == "gk"
    assert body["generationConfig"]["maxOutputTokens"] == STREAM_MAX_TOKENS
    assert wire.clients[0]["http_options"].timeout == STREAM_TIMEOUT_S * 1000


def test_gemini_stop_has_no_marker(wire, monkeypatch):
    pytest.importorskip("google.genai")
    wire.handler = _gemini_stream("STOP", ["Done."])
    assert list(stream_gemini("m", "p", "t", "gk")) == ["Done."]


def test_gemini_requires_a_key(monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        list(stream_gemini("m", "p", "t", ""))


def test_stream_ollama_yields_until_done(monkeypatch):
    import httpx

    lines = [{"response": "a"}, "not json", {"response": "b"},
             {"response": "", "done": True}, {"response": "never"}]
    body = "\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines)

    def handler(req):
        assert req.url.path == "/api/generate"
        assert json.loads(req.content)["stream"] is True
        return httpx.Response(200, content=body.encode())

    orig = httpx.Client.__init__

    def init(self, *a, **k):
        assert k["timeout"] == STREAM_TIMEOUT_S
        k["transport"] = httpx.MockTransport(handler)
        orig(self, *a, **k)
    monkeypatch.setattr(httpx.Client, "__init__", init)
    assert list(stream_ollama("m", "p", "t", "http://ollama:11434/")) == ["a", "b", ""]


def test_stream_ollama_sizes_num_ctx_to_the_transcript(monkeypatch):
    import httpx
    from llm_streams import (OLLAMA_MAX_CTX, OLLAMA_MIN_CTX,
                             STREAM_MAX_TOKENS, ollama_num_ctx)

    transcript = "word " * 12_000
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        return httpx.Response(200, content=b'{"response": "", "done": true}')

    orig = httpx.Client.__init__

    def init(self, *a, **k):
        k["transport"] = httpx.MockTransport(handler)
        orig(self, *a, **k)
    monkeypatch.setattr(httpx.Client, "__init__", init)
    list(stream_ollama("m", "p", transcript, "http://ollama:11434"))

    num_ctx = sent["options"]["num_ctx"]
    assert num_ctx >= len(sent["prompt"]) // 3 + STREAM_MAX_TOKENS
    assert num_ctx % 1024 == 0
    assert ollama_num_ctx("") == OLLAMA_MIN_CTX
    assert ollama_num_ctx("x" * 10_000_000) == OLLAMA_MAX_CTX


def test_resolve_streamer_routes_each_backend(monkeypatch):
    import llm_widgets as lw

    seen = []
    monkeypatch.setattr(lw, "stream_gemini", lambda *a: seen.append(("gemini", a)))
    monkeypatch.setattr(lw, "stream_anthropic", lambda *a: seen.append(("anthropic", a)))
    monkeypatch.setattr(lw, "stream_openai_compatible",
                        lambda *a: seen.append(("openai", a)))
    monkeypatch.setattr(lw, "cloud_key", lambda be: f"key-{be}")
    for be in ("gemini", "anthropic", "groq", "mistral"):
        lw.resolve_streamer(be, "m", "p", "t")()
    assert [w for w, _ in seen] == ["gemini", "anthropic", "openai", "openai"]
    assert seen[2][1][0] == "https://api.groq.com/openai/v1"
    assert seen[3][1][-1] == "key-mistral"


def test_gemini_key_falls_back_to_google_api_key(monkeypatch):
    import streamlit as st
    import llm_widgets as lw

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "goog")
    st.session_state.pop("gemini_api_key", None)
    assert lw.cloud_key("gemini") == "goog"
    assert lw.provider_key("gemini") == "goog"
    assert lw.missing_key_for("gemini") is None


def test_missing_sdk_hint(monkeypatch):
    import importlib.util
    import llm_widgets as lw

    assert lw.missing_sdk_hint("groq") is None
    monkeypatch.delitem(sys.modules, "anthropic", raising=False)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n: None if n == "anthropic" else real(n))
    assert lw.missing_sdk_hint("anthropic") == "pip install anthropic"


def test_provider_key_resolves_session_without_env_export(monkeypatch):
    import os

    import streamlit as st
    import llm_widgets

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    st.session_state["anthropic_api_key"] = "sk-session-only"
    try:
        assert llm_widgets.provider_key("anthropic") == "sk-session-only"
        assert "ANTHROPIC_API_KEY" not in os.environ
    finally:
        del st.session_state["anthropic_api_key"]


def test_provider_key_env_fallback_without_env_export(monkeypatch):
    import streamlit as st
    import llm_widgets

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    st.session_state.pop("anthropic_api_key", None)
    try:
        assert llm_widgets.provider_key("anthropic") == "sk-from-env"
    finally:
        monkeypatch.delenv("ANTHROPIC_API_KEY")


def test_live_model_ids_empty_without_a_key(monkeypatch):
    import streamlit as st
    import llm_widgets

    for prov in ("anthropic", "openai", "gemini"):
        monkeypatch.delenv(
            llm_widgets.PROVIDER_KEY_ENV[prov], raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        st.session_state.pop(
            llm_widgets.PROVIDER_KEY_SESSION[prov], None)
    llm_widgets._listed_ids.clear()
    for prov in ("anthropic", "openai", "gemini"):
        assert llm_widgets.live_model_ids(prov) == []

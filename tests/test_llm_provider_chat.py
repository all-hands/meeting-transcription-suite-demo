from __future__ import annotations

import json

import pytest

import engine_bridge

engine_bridge.ensure_path()

httpx2 = pytest.importorskip("httpx2")


class Wire:
    def __init__(self):
        self.clients: list[dict] = []
        self.requests: list[tuple[str, dict, dict]] = []
        self.handler = None

    def _respond(self, req):
        body = json.loads(req.content) if req.content else {}
        self.requests.append((str(req.url), dict(req.headers), body))
        return self.handler(req, body)

    def client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self._respond))


@pytest.fixture
def wire(monkeypatch):
    w = Wire()
    import openai
    orig_o = openai.OpenAI.__init__

    def o_init(self, *a, **k):
        w.clients.append({"sdk": "openai", **k})
        k["http_client"] = w.client()
        orig_o(self, *a, **k)
    monkeypatch.setattr(openai.OpenAI, "__init__", o_init)

    try:
        import anthropic
    except ImportError:
        anthropic = None
    if anthropic is not None:
        orig_a = anthropic.Anthropic.__init__

        def a_init(self, *a, **k):
            w.clients.append({"sdk": "anthropic", **k})
            k["http_client"] = w.client()
            orig_a(self, *a, **k)
        monkeypatch.setattr(anthropic.Anthropic, "__init__", a_init)

    try:
        from google import genai
        from google.genai import types as gtypes
    except ImportError:
        genai = None
    if genai is not None:
        orig_g = genai.Client.__init__

        def g_init(self, *a, **k):
            w.clients.append({"sdk": "genai", **k})
            opts = k.get("http_options") or {}
            if isinstance(opts, gtypes.HttpOptions):
                opts = opts.model_dump(exclude_none=True)
            k["http_options"] = {**opts, "httpx_client": w.client()}
            orig_g(self, *a, **k)
        monkeypatch.setattr(genai.Client, "__init__", g_init)
    return w


def openai_reply(content, finish="stop"):
    return httpx2.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}]})


def anthropic_reply(text, stop="end_turn"):
    return httpx2.Response(200, json={
        "id": "m", "type": "message", "role": "assistant", "model": "m",
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}})


def gemini_reply(text, finish="STOP"):
    parts = [{"text": text}] if text else []
    return httpx2.Response(200, json={"candidates": [{
        "content": {"role": "model", "parts": parts}, "finishReason": finish}]})


@pytest.fixture
def polish():
    import polish as mod
    return mod


def test_anthropic_call_is_accepted_by_the_installed_sdk(wire, polish):
    pytest.importorskip("anthropic")
    wire.handler = lambda req, body: anthropic_reply("cleaned")
    out = polish.provider_chat(provider="anthropic", system="sys", user="usr",
                               model="m", api_key="sk-x", max_tokens=512,
                               temperature=0.2)
    assert out == "cleaned"
    url, headers, body = wire.requests[0]
    assert url.endswith("/v1/messages")
    assert headers["authorization"] == "Bearer sk-x"
    assert body["max_tokens"] == 512 and body["system"] == "sys"
    assert "temperature" not in body


def test_anthropic_empty_reply_at_the_cap_raises(wire, polish):
    pytest.importorskip("anthropic")
    wire.handler = lambda req, body: anthropic_reply("", stop="max_tokens")
    with pytest.raises(RuntimeError, match="token cap"):
        polish.provider_chat(provider="anthropic", system="s", user="u",
                             api_key="k")


def test_openai_sends_the_completion_floor_and_no_temperature(wire, polish):
    wire.handler = lambda req, body: openai_reply("ok")
    out = polish.provider_chat(provider="openai", system="s", user="u",
                               model="m", api_key="sk-o", max_tokens=1024,
                               temperature=0.1)
    assert out == "ok"
    url, headers, body = wire.requests[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["authorization"] == "Bearer sk-o"
    assert body["max_completion_tokens"] == polish.OPENAI_MIN_COMPLETION_TOKENS == 4096
    assert "temperature" not in body and "max_tokens" not in body


def test_openai_empty_reply_at_the_cap_raises(wire, polish):
    wire.handler = lambda req, body: openai_reply("", finish="length")
    with pytest.raises(RuntimeError, match="token cap"):
        polish.provider_chat(provider="openai", system="s", user="u",
                             api_key="k")


def test_polish_falls_back_and_caches_nothing_on_an_empty_capped_reply(
        wire, polish, tmp_path, monkeypatch):
    monkeypatch.setattr(polish, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(polish, "_punct_only", lambda t, language=None: t)
    wire.handler = lambda req, body: openai_reply("", finish="length")
    out = polish.polish_text("we we ship", level="llm", provider="openai",
                             api_key="k")
    assert out == "we ship"
    assert not list(tmp_path.glob("*.txt"))


def test_ollama_call_has_a_timeout_no_retries_and_top_p(wire, polish):
    wire.handler = lambda req, body: openai_reply("Ok.")
    out = polish.provider_chat(provider="ollama", system="s", user="u",
                               model="gemma3:4b", max_tokens=10,
                               temperature=0.1, timeout=120)
    assert out == "Ok."
    client = wire.clients[0]
    assert client["timeout"] == 120 and client["max_retries"] == 0
    url, _headers, body = wire.requests[0]
    assert url == f"{polish.DEFAULT_OLLAMA_URL.rstrip('/')}/v1/chat/completions"
    assert body["top_p"] == 0.9 and body["temperature"] == 0.1
    assert body["max_tokens"] == 10


def test_ollama_server_error_is_not_retried(wire, polish):
    wire.handler = lambda req, body: httpx2.Response(500, json={"error": "boom"})
    with pytest.raises(Exception):
        polish.provider_chat(provider="ollama", system="s", user="u")
    assert len(wire.requests) == 1


def test_pipelines_pass_their_own_timeouts(monkeypatch, polish):
    import condense
    seen = []
    monkeypatch.setattr(polish, "provider_chat",
                        lambda **kw: seen.append(kw["timeout"]) or "x")
    monkeypatch.setattr(condense, "provider_chat",
                        lambda **kw: seen.append(kw["timeout"]) or "x")
    polish._llm_clean("t", "ollama", None, None)
    condense._llm_condense("t", "sys", "ollama", "m")
    assert seen == [polish.POLISH_TIMEOUT_S, condense.CONDENSE_TIMEOUT_S] == [120, 180]


def test_list_ollama_models_has_a_short_timeout_and_no_retries(wire, polish):
    wire.handler = lambda req, body: httpx2.Response(200, json={
        "object": "list", "data": [{"id": "b", "object": "model", "created": 0,
                                    "owned_by": "x"},
                                   {"id": "a", "object": "model", "created": 0,
                                    "owned_by": "x"}]})
    assert polish.list_ollama_models() == ["a", "b"]
    assert wire.clients[0]["timeout"] == 2 and wire.clients[0]["max_retries"] == 0


def test_gemini_call_and_empty_capped_reply(wire, polish, monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    wire.handler = lambda req, body: gemini_reply("Hello.")
    assert polish.provider_chat(provider="gemini", system="s", user="u",
                                api_key="gk", max_tokens=64) == "Hello."
    url, headers, body = wire.requests[0]
    assert ":generateContent" in url and headers["x-goog-api-key"] == "gk"
    assert body["generationConfig"]["maxOutputTokens"] == 64
    wire.handler = lambda req, body: gemini_reply("", finish="MAX_TOKENS")
    with pytest.raises(RuntimeError, match="token cap"):
        polish.provider_chat(provider="gemini", system="s", user="u",
                             api_key="gk")


def test_unknown_provider_and_absent_sdk(monkeypatch, polish):
    import importlib.util
    import sys

    with pytest.raises(ValueError, match="Unknown LLM provider"):
        polish.provider_chat(provider="nonsense", system="s", user="u")
    monkeypatch.delitem(sys.modules, "openai", raising=False)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name: None if name == "openai" else real_find_spec(name))
    with pytest.raises(RuntimeError, match="pip install openai"):
        polish.provider_chat(provider="ollama", system="s", user="u")

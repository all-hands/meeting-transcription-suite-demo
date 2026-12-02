import os
import sys
from typing import Optional

LLM_PROVIDERS = ("ollama", "anthropic", "openai", "gemini")
PROVIDER_OLLAMA    = LLM_PROVIDERS[0]
PROVIDER_ANTHROPIC = LLM_PROVIDERS[1]
PROVIDER_OPENAI    = LLM_PROVIDERS[2]
PROVIDER_GEMINI    = LLM_PROVIDERS[3]

DEFAULT_OLLAMA_URL    = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL  = "llama3.2:latest"
DEFAULT_ANTHROPIC_MDL = "claude-haiku-5-5"
DEFAULT_OPENAI_MDL    = "gpt-6-luna"
DEFAULT_GEMINI_MDL    = "gemini-flash-latest"

OPENAI_MIN_COMPLETION_TOKENS = 4096

OLLAMA_TOP_P = 0.9


_PROVIDER_SDK = {
    PROVIDER_OLLAMA:    ("openai", "openai"),
    PROVIDER_ANTHROPIC: ("anthropic", "anthropic"),
    PROVIDER_OPENAI:    ("openai", "openai"),
    PROVIDER_GEMINI:    ("google-genai", "google.genai"),
}


def provider_chat(
    *,
    provider: str,
    system: str,
    user: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    timeout: float = 120,
) -> str:
    import importlib.util

    if provider not in _PROVIDER_SDK:
        raise ValueError(
            f"Unknown LLM provider: {provider!r}. "
            f"Choose one of {LLM_PROVIDERS}."
        )
    package, import_name = _PROVIDER_SDK[provider]
    if import_name not in sys.modules:
        try:
            spec = importlib.util.find_spec(import_name)
        except ModuleNotFoundError:
            spec = None
        if spec is None:
            raise RuntimeError(
                f"{provider} provider requires `pip install {package}`."
            )
    chosen = model or LLM_DEFAULT_MODEL[provider]

    if provider == PROVIDER_OLLAMA:
        from openai import OpenAI  # type: ignore
        client = OpenAI(
            base_url=f"{DEFAULT_OLLAMA_URL.rstrip('/')}/v1",
            api_key="ollama",
            timeout=timeout,
            max_retries=0,
        )
        resp = client.chat.completions.create(
            model=chosen,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=OLLAMA_TOP_P,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        choice = resp.choices[0]
        return _reply_or_raise(provider, choice.message.content,
                               choice.finish_reason, ("length",))

    if provider == PROVIDER_ANTHROPIC:
        import anthropic  # type: ignore
        client = anthropic.Anthropic(api_key=api_key or None, timeout=timeout)
        msg = client.messages.create(
            model=chosen,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return _reply_or_raise(
            provider,
            "".join(b.text for b in msg.content if hasattr(b, "text")),
            msg.stop_reason, ("max_tokens", "model_context_window_exceeded"))

    if provider == PROVIDER_OPENAI:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=api_key or None, timeout=timeout)
        resp = client.chat.completions.create(
            model=chosen,
            max_completion_tokens=max(max_tokens, OPENAI_MIN_COMPLETION_TOKENS),
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        choice = resp.choices[0]
        return _reply_or_raise(provider, choice.message.content,
                               choice.finish_reason, ("length",))

    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
    key = api_key or os.environ.get("GEMINI_API_KEY") \
        or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) env var.")
    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=int(timeout * 1000)),
    )
    resp = client.models.generate_content(
        model=chosen,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    reason = None
    for candidate in resp.candidates or []:
        fr = getattr(candidate, "finish_reason", None)
        if fr is not None:
            reason = getattr(fr, "name", str(fr))
    return _reply_or_raise(provider, resp.text, reason, ("MAX_TOKENS",))


def _reply_or_raise(provider: str, text: Optional[str], stop: Optional[str],
                    cap_reasons: tuple[str, ...]) -> str:
    out = (text or "").strip()
    if out:
        return out
    if stop in cap_reasons:
        raise RuntimeError(
            f"{provider} returned an empty reply: the token cap was hit "
            f"(stop reason {stop!r}) before any output text."
        )
    raise RuntimeError(f"{provider} returned an empty reply (stop reason {stop!r}).")


LLM_DEFAULT_MODEL = {
    PROVIDER_OLLAMA:    DEFAULT_OLLAMA_MODEL,
    PROVIDER_ANTHROPIC: DEFAULT_ANTHROPIC_MDL,
    PROVIDER_OPENAI:    DEFAULT_OPENAI_MDL,
    PROVIDER_GEMINI:    DEFAULT_GEMINI_MDL,
}

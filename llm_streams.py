from __future__ import annotations

import json
import os


def _full_prompt(prompt: str, transcript: str) -> str:
    return f"{prompt}\n\n---\n\nTRANSCRIPT:\n\n{transcript}"


def _check_status(url: str, response) -> None:
    if response.status_code != 200:
        body = response.read().decode(errors="replace")[:500]
        raise RuntimeError(f"HTTP {response.status_code} from {url}: {body}")


STREAM_TIMEOUT_S = 300
STREAM_MAX_TOKENS = 4096

OLLAMA_CHARS_PER_TOKEN = 3
OLLAMA_CTX_STEP = 1024
OLLAMA_MIN_CTX = 4096
OLLAMA_MAX_CTX = 131072


def ollama_num_ctx(prompt_text: str) -> int:
    need = len(prompt_text) // OLLAMA_CHARS_PER_TOKEN + STREAM_MAX_TOKENS
    stepped = -(-need // OLLAMA_CTX_STEP) * OLLAMA_CTX_STEP
    return max(OLLAMA_MIN_CTX, min(OLLAMA_MAX_CTX, stepped))


TRUNCATION_STOP_REASONS = {"max_tokens", "length", "model_context_window_exceeded"}

TRUNCATION_MARKER = (
    f"\n\n> ⚠️ **Truncated at the {STREAM_MAX_TOKENS:,}-token output cap** — "
    "this response ends before the model finished."
)


def stream_ollama(model: str, prompt: str, transcript: str, base_url: str):
    import httpx

    url = f"{base_url.rstrip('/')}/api/generate"
    full = _full_prompt(prompt, transcript)
    with httpx.Client(timeout=STREAM_TIMEOUT_S) as client:
        with client.stream(
            "POST",
            url,
            json={"model": model, "prompt": full,
                  "stream": True,
                  "options": {"num_ctx": ollama_num_ctx(full)}},
        ) as response:
            _check_status(url, response)
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in data:
                    raise RuntimeError(f"Ollama error: {data['error']}")
                if "response" in data:
                    yield data["response"]
                if data.get("done"):
                    break


def stream_anthropic(model: str, prompt: str, transcript: str, api_key: str):
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError(
            "Anthropic streaming requires `pip install anthropic`."
        ) from exc

    client = anthropic.Anthropic(api_key=api_key or None,
                                 timeout=STREAM_TIMEOUT_S)
    with client.messages.stream(
        model=model,
        max_tokens=STREAM_MAX_TOKENS,
        messages=[{"role": "user",
                   "content": _full_prompt(prompt, transcript)}],
    ) as stream:
        for text in stream.text_stream:
            yield text
        final = stream.get_final_message()
    if (final.stop_reason or "") in TRUNCATION_STOP_REASONS:
        yield TRUNCATION_MARKER


def stream_openai_compatible(
    base_url: str, model: str, prompt: str, transcript: str, api_key: str,
):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "This backend requires `pip install openai`."
        ) from exc

    client = OpenAI(base_url=base_url, api_key=api_key or "n/a",
                    timeout=STREAM_TIMEOUT_S)
    finish_reason = ""
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user",
                   "content": _full_prompt(prompt, transcript)}],
        stream=True,
        max_tokens=STREAM_MAX_TOKENS,
    )
    for chunk in stream:
        choice = (chunk.choices or [None])[0]
        if choice is None:
            continue
        text = getattr(choice.delta, "content", None) if choice.delta else None
        if text:
            yield text
        if choice.finish_reason:
            finish_reason = choice.finish_reason
    if finish_reason.lower() in TRUNCATION_STOP_REASONS:
        yield TRUNCATION_MARKER


def stream_gemini(model: str, prompt: str, transcript: str, api_key: str):
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Gemini streaming requires `pip install google-genai`."
        ) from exc

    key = api_key or os.environ.get("GEMINI_API_KEY") \
        or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) env var.")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=STREAM_TIMEOUT_S * 1000))
    finish_reason = ""
    stream = client.models.generate_content_stream(
        model=model,
        contents=_full_prompt(prompt, transcript),
        config=types.GenerateContentConfig(
            max_output_tokens=STREAM_MAX_TOKENS,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text
        for candidate in chunk.candidates or []:
            reason = getattr(candidate, "finish_reason", None)
            if reason is not None:
                finish_reason = getattr(reason, "name", str(reason))
    if finish_reason.lower() in TRUNCATION_STOP_REASONS:
        yield TRUNCATION_MARKER

from __future__ import annotations

import hashlib
import os

import streamlit as st

import demo
from widgets import key_input, pinned_index, pinned_selectbox
from llm_streams import (stream_anthropic, stream_gemini,
                         stream_openai_compatible, stream_ollama)

import engine_bridge

engine_bridge.ensure_path()
import polish as _polish
PROVIDER_OLLAMA    = _polish.PROVIDER_OLLAMA
PROVIDER_ANTHROPIC = _polish.PROVIDER_ANTHROPIC
PROVIDER_OPENAI    = _polish.PROVIDER_OPENAI
PROVIDER_GEMINI    = _polish.PROVIDER_GEMINI

BACKEND_GROQ    = "groq"
BACKEND_MISTRAL = "mistral"

PROVIDER_KEY_ENV = {
    PROVIDER_ANTHROPIC: "ANTHROPIC_API_KEY",
    PROVIDER_OPENAI:    "OPENAI_API_KEY",
    PROVIDER_GEMINI:    "GEMINI_API_KEY",
}

PROVIDER_PIP_INSTALL = {
    PROVIDER_ANTHROPIC: "pip install anthropic",
    PROVIDER_OPENAI:    "pip install openai",
    PROVIDER_GEMINI:    "pip install google-genai",
}

PROVIDER_KEY_SESSION = {
    PROVIDER_ANTHROPIC: "anthropic_api_key",
    PROVIDER_OPENAI:    "openai_api_key",
    PROVIDER_GEMINI:    "gemini_api_key",
}
PROVIDER_PICKER_BLURB = {
    PROVIDER_OLLAMA:    f"local, no API cost (uses {_polish.DEFAULT_OLLAMA_URL})",
    PROVIDER_ANTHROPIC: "Claude",
    PROVIDER_OPENAI:    "GPT",
    PROVIDER_GEMINI:    "Gemini",
}


ENV_KEY_FALLBACK = {"GEMINI_API_KEY": "GOOGLE_API_KEY"}


def env_key(env_var: str) -> str:
    return os.environ.get(env_var, "") or os.environ.get(
        ENV_KEY_FALLBACK.get(env_var, ""), "")


_SDK_FOR = {
    PROVIDER_OLLAMA:    ("openai", "openai"),
    PROVIDER_OPENAI:    ("openai", "openai"),
    PROVIDER_ANTHROPIC: ("anthropic", "anthropic"),
    PROVIDER_GEMINI:    ("google-genai", "google.genai"),
    BACKEND_GROQ:       ("openai", "openai"),
    BACKEND_MISTRAL:    ("openai", "openai"),
}


def missing_sdk_hint(backend: str) -> str | None:
    import importlib.util
    import sys

    package, import_name = _SDK_FOR.get(backend, (None, None))
    if import_name is None or import_name in sys.modules:
        return None
    try:
        spec = importlib.util.find_spec(import_name)
    except (ImportError, ValueError):
        spec = None
    return None if spec is not None else f"pip install {package}"


def provider_key(provider: str) -> str:
    if demo.demo_mode():
        return ""
    env_var = PROVIDER_KEY_ENV.get(provider, "")
    session_key = PROVIDER_KEY_SESSION.get(provider, "")
    return (st.session_state.get(session_key) if session_key else "") \
        or (env_key(env_var) if env_var else "")

PROVIDER_DEFAULT_MODEL = {
    PROVIDER_OLLAMA:    _polish.DEFAULT_OLLAMA_MODEL,
    PROVIDER_ANTHROPIC: _polish.DEFAULT_ANTHROPIC_MDL,
    PROVIDER_OPENAI:    _polish.DEFAULT_OPENAI_MDL,
    PROVIDER_GEMINI:    _polish.DEFAULT_GEMINI_MDL,
}
OLLAMA_FIX_MODEL = "qwen2.5:7b-instruct"
LOCAL_OLLAMA_LABEL = "Ollama (Local)"

SPEC_KEY_LABEL      = "label"
SPEC_KEY_KEY_LABEL  = "key_label"
SPEC_KEY_KEY_HELP   = "key_help"
SPEC_KEY_ENV_VAR    = "env_var"
SPEC_KEY_SESSION_KEY = "session_key"
SPEC_KEY_URL        = "url"
SPEC_KEY_MODELS     = "models"

CLOUD_BACKENDS: dict[str, dict] = {
    PROVIDER_ANTHROPIC: {
        SPEC_KEY_LABEL:      "Anthropic API",
        SPEC_KEY_KEY_LABEL:  "Anthropic API Key",
        SPEC_KEY_ENV_VAR:    PROVIDER_KEY_ENV[PROVIDER_ANTHROPIC],
        SPEC_KEY_SESSION_KEY: PROVIDER_KEY_SESSION[PROVIDER_ANTHROPIC],
        SPEC_KEY_MODELS: [
            ("claude-haiku-5-5", "Haiku 5.5 — fastest, cheapest (default)"),
            ("claude-sonnet-5-5", "Sonnet 5.5 — balanced"),
            ("claude-opus-5-5", "Opus 5.5 — highest quality"),
            ("claude-fable-5-2", "Fable 5.2 — most capable"),
        ],
    },
    BACKEND_GROQ: {
        SPEC_KEY_LABEL:      "Groq API",
        SPEC_KEY_KEY_LABEL:  "Groq API Key",
        SPEC_KEY_KEY_HELP:   "Free tier available at console.groq.com",
        SPEC_KEY_ENV_VAR:    "GROQ_API_KEY",
        SPEC_KEY_SESSION_KEY: "groq_api_key",
        SPEC_KEY_URL:        "https://api.groq.com/openai/v1",
        SPEC_KEY_MODELS: [
            ("openai/gpt-oss-20b", "GPT-OSS 20B — very fast, low cost"),
            ("openai/gpt-oss-120b", "GPT-OSS 120B — high quality"),
        ],
    },
    BACKEND_MISTRAL: {
        SPEC_KEY_LABEL:      "Mistral API",
        SPEC_KEY_KEY_LABEL:  "Mistral API Key",
        SPEC_KEY_ENV_VAR:    "MISTRAL_API_KEY",
        SPEC_KEY_SESSION_KEY: "mistral_api_key",
        SPEC_KEY_URL:        "https://api.mistral.ai/v1",
        SPEC_KEY_MODELS: [
            ("mistral-small-latest", "Mistral Small 4 — fast, affordable"),
            ("mistral-large-4", "Mistral Large 4 — highest quality"),
        ],
    },
    PROVIDER_GEMINI: {
        SPEC_KEY_LABEL:      "Gemini API",
        SPEC_KEY_KEY_LABEL:  "Gemini API Key",
        SPEC_KEY_ENV_VAR:    PROVIDER_KEY_ENV[PROVIDER_GEMINI],
        SPEC_KEY_SESSION_KEY: PROVIDER_KEY_SESSION[PROVIDER_GEMINI],
        SPEC_KEY_MODELS: [
            (_polish.DEFAULT_GEMINI_MDL,
             "Gemini Flash (latest alias) — fast (default)"),
            ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite — fastest, cheapest"),
            ("gemini-3.8-flash", "Gemini 3.8 Flash — most intelligent Flash"),
            ("gemini-4-argon", "Gemini 4 Argon — flagship reasoning"),
        ],
    },
}

CLOUD_PICKER_MODELS: dict[str, list[tuple[str, str]]] = {
    PROVIDER_ANTHROPIC: CLOUD_BACKENDS[PROVIDER_ANTHROPIC][SPEC_KEY_MODELS],
    PROVIDER_OPENAI: [
        ("gpt-6-luna", "GPT-6 Luna — fast, cheap (default)"),
        ("gpt-6.1-terra", "GPT-6.1 Terra — fast, efficient"),
        ("gpt-6.1-sol", "GPT-6.1 Sol — balanced"),
        ("gpt-6-astra", "GPT-6 Astra — highest quality"),
    ],
    PROVIDER_GEMINI: CLOUD_BACKENDS[PROVIDER_GEMINI][SPEC_KEY_MODELS],
}
CUSTOM_MODEL_OPTION = "__custom__"


def cloud_key(backend: str) -> str:
    if demo.demo_mode():
        return ""
    spec = CLOUD_BACKENDS[backend]
    return (
        st.session_state.get(spec[SPEC_KEY_SESSION_KEY])
        or env_key(spec[SPEC_KEY_ENV_VAR])
    )


def resolve_streamer(backend: str, model: str, prompt: str, transcript: str):
    spec = CLOUD_BACKENDS[backend]
    key = cloud_key(backend)
    if backend == PROVIDER_GEMINI:
        return lambda: stream_gemini(model, prompt, transcript, key)
    if spec.get(SPEC_KEY_URL):
        return lambda: stream_openai_compatible(
            spec[SPEC_KEY_URL], model, prompt, transcript, key)
    return lambda: stream_anthropic(model, prompt, transcript, key)


LIVE_LIST_TIMEOUT_S = 5
LIVE_LIST_TTL_S = 3600


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


@st.cache_data(ttl=LIVE_LIST_TTL_S, show_spinner=False)
def _listed_ids(sdk: str, base_url: str, key_fp: str, _key: str) -> list[str]:
    del key_fp
    if sdk == PROVIDER_ANTHROPIC:
        import anthropic
        client = anthropic.Anthropic(api_key=_key, timeout=LIVE_LIST_TIMEOUT_S,
                                     max_retries=0)
        return sorted({m.id for m in client.models.list()})
    if sdk == PROVIDER_GEMINI:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=_key, http_options=types.HttpOptions(
            timeout=LIVE_LIST_TIMEOUT_S * 1000,
            retry_options=types.HttpRetryOptions(attempts=1)))
        return sorted({m.name.removeprefix("models/")
                       for m in client.models.list() if m.name})
    from openai import OpenAI
    client = OpenAI(base_url=base_url or None, api_key=_key,
                    timeout=LIVE_LIST_TIMEOUT_S, max_retries=0)
    return sorted({m.id for m in client.models.list()})


def _live_ids(sdk: str, key: str, base_url: str = "") -> list[str]:
    if not key or demo.demo_mode():
        return []
    try:
        return _listed_ids(sdk, base_url, _key_fingerprint(key), key)
    except Exception:
        return []


def live_model_ids(provider: str) -> list[str]:
    if provider == PROVIDER_OLLAMA:
        _reachable, installed = ollama_catalog()
        return installed
    if provider not in PROVIDER_KEY_ENV:
        return []
    return _live_ids(provider, provider_key(provider))


def live_backend_ids(backend: str) -> list[str]:
    spec = CLOUD_BACKENDS.get(backend)
    if spec is None:
        return []
    url = spec.get(SPEC_KEY_URL, "")
    return _live_ids("openai" if url else backend, cloud_key(backend), url)


def ollama_catalog() -> tuple[bool, list[str]]:
    if demo.demo_mode():
        return True, list(demo.DEMO_OLLAMA_MODELS)
    try:
        import httpx
        base = _polish.DEFAULT_OLLAMA_URL.rstrip("/")
        r = httpx.get(f"{base}/api/tags", timeout=2)
        r.raise_for_status()
        return True, [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return False, []

def ollama_model_input(
    *,
    key: str,
    label: str = "Model",
    default_model: str | None = None,
    installed: list[str] | None = None,
) -> tuple[str | None, bool]:
    if installed is None:
        _, installed = ollama_catalog()
    preset = default_model or PROVIDER_DEFAULT_MODEL[PROVIDER_OLLAMA]
    if installed:
        model = st.selectbox(label, installed,
                             index=pinned_index(installed, preset), key=key)
    else:
        st.warning(_ollama_unreachable_msg(preset, verb="pick again"))
        model = st.text_input(
            label,
            value=preset,
            key=key,
            help=(
                "Model name as shown in `ollama list`. The run fails at "
                "run-time if Ollama isn't reachable."
            ),
        )
    return model, bool(installed)

def _ollama_unreachable_msg(preset: str, *, verb: str) -> str:
    return (
        f"Couldn't reach Ollama at {_polish.DEFAULT_OLLAMA_URL} — or no "
        f"models are installed. Start it (`ollama serve`) and pull a "
        f"model (`ollama pull {preset}`), then {verb}."
    )


def ollama_run_error(preset: str | None = None) -> None:
    preset = preset or PROVIDER_DEFAULT_MODEL[PROVIDER_OLLAMA]
    st.error(_ollama_unreachable_msg(preset, verb="run again"))


def render_model_picker(
    *,
    key_prefix: str,
    default_provider: str = PROVIDER_OLLAMA,
    default_model: str | None = None,
    label: str | None = None,
    ollama_installed: list[str] | None = None,
    hide_providers: tuple[str, ...] = (),
) -> tuple[str, str]:
    if label:
        st.markdown(f"**{label}**")

    providers = [p for p in _polish.LLM_PROVIDERS if p not in hide_providers]
    prov_idx = pinned_index(providers, default_provider)

    name_w = max(map(len, providers))
    provider_help = "\n".join(
        f"{p:<{name_w}} — {PROVIDER_PICKER_BLURB[p]}"
        + (f" (needs {PROVIDER_KEY_ENV[p]})" if p in PROVIDER_KEY_ENV else "")
        for p in providers
    )

    col_prov, col_mod = st.columns([1, 2])
    with col_prov:
        provider = st.selectbox(
            "Provider",
            providers,
            index=prov_idx,
            key=f"{key_prefix}_prov",
            help=provider_help,
            format_func=lambda p: p + (" (not installed)"
                                       if missing_sdk_hint(p) else ""),
        )
        if hint := missing_sdk_hint(provider):
            st.warning(f"The {provider} SDK is not installed: `{hint}`.")

    with col_mod:
        if provider == PROVIDER_OLLAMA:
            model, _ = ollama_model_input(
                key=f"{key_prefix}_mod",
                default_model=default_model,
                installed=ollama_installed,
            )
        else:
            wanted = default_model or PROVIDER_DEFAULT_MODEL[provider]
            labels = dict(CLOUD_PICKER_MODELS[provider])
            for mid in live_model_ids(provider):
                labels.setdefault(mid, mid)
            picked = pinned_selectbox(
                f"{provider.title()} model",
                [*labels, CUSTOM_MODEL_OPTION],
                default=wanted if wanted in labels else CUSTOM_MODEL_OPTION,
                format_func=lambda m: labels.get(m, "Other — type a model id…"),
                key=f"{key_prefix}_mod_{provider}",
            )
            model = (st.text_input(
                "Model id", value="" if wanted in labels else wanted,
                key=f"{key_prefix}_mod_custom_{provider}",
            ).strip() if picked == CUSTOM_MODEL_OPTION else picked)

    env_var = missing_key_for(provider)
    if env_var:
        key_input(
            env_var,
            env_var=env_var,
            session_key=PROVIDER_KEY_SESSION[provider],
            widget_key=f"{key_prefix}_key",
            help=(
                f"Set `{env_var}` in your shell to skip this prompt. "
                "Pasted keys live in this session only — not persisted."
            ),
        )

    return provider, model


def missing_key_for(provider: str) -> str | None:
    if demo.demo_mode():
        return None
    env_var = PROVIDER_KEY_ENV.get(provider)
    if env_var and not provider_key(provider):
        return env_var
    return None

def stop_on_missing_key(provider: str) -> None:
    var = missing_key_for(provider)
    if var:
        st.error(
            f"Cannot run: `{var}` is not set. "
            "Set it in your environment or paste it in the key field above."
        )
        st.stop()


def ollama_stream(model: str, prompt: str, transcript: str):
    return stream_ollama(model, prompt, transcript,
                         base_url=_polish.DEFAULT_OLLAMA_URL)

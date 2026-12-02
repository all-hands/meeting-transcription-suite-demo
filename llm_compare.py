from __future__ import annotations

import time

import streamlit as st

from llm_widgets import (OLLAMA_FIX_MODEL, PROVIDER_DEFAULT_MODEL,
                         PROVIDER_OLLAMA, missing_key_for,
                         render_model_picker)
from display_formats import exc_str
from widgets import progress_run


GEMMA2_COMPARE_MODEL = "gemma2:9b"
MISTRAL_NEMO_COMPARE_MODEL = "mistral-nemo:12b"

CMP_KEY_PROVIDER = "provider"
CMP_KEY_MODEL    = "model"
CMP_KEY_RESULT   = "result"
CMP_KEY_ELAPSED  = "elapsed"
CMP_KEY_ERROR    = "error"

DEFAULT_COMPARE_LINEUP = [
    {CMP_KEY_PROVIDER: PROVIDER_OLLAMA, CMP_KEY_MODEL: OLLAMA_FIX_MODEL},
    {CMP_KEY_PROVIDER: PROVIDER_OLLAMA, CMP_KEY_MODEL: MISTRAL_NEMO_COMPARE_MODEL},
    {CMP_KEY_PROVIDER: PROVIDER_OLLAMA, CMP_KEY_MODEL: GEMMA2_COMPARE_MODEL},
]

def compare_lineup(cloud_provider: str) -> list[dict]:
    return DEFAULT_COMPARE_LINEUP + [
        {CMP_KEY_PROVIDER: cloud_provider,
         CMP_KEY_MODEL: PROVIDER_DEFAULT_MODEL[cloud_provider]},
    ]

def compare_mode_radio(single_label: str, n: int, *, label: str = "Mode",
                       key: str | None = None,
                       help: str | None = None) -> str:
    options = [single_label, f"Compare {n} models"]
    return st.radio(label, options, horizontal=True, key=key, help=help)

def render_compare_slots(
    *,
    default_lineup: list[dict],
    ollama_installed: list[str],
    picker=render_model_picker,
) -> list[dict]:
    configs: list[dict] = []
    for i, default in enumerate(default_lineup):
        with st.container(border=True):
            default_model = default[CMP_KEY_MODEL]
            if (default[CMP_KEY_PROVIDER] == PROVIDER_OLLAMA
                    and ollama_installed
                    and default_model not in ollama_installed):
                default_model = ollama_installed[0]
            prov, mod = picker(
                key_prefix=f"cmp_{i}",
                default_provider=default[CMP_KEY_PROVIDER],
                default_model=default_model,
                label=f"Slot {i+1}",
                ollama_installed=ollama_installed,
            )
            configs.append({CMP_KEY_PROVIDER: prov, CMP_KEY_MODEL: mod})
    return configs


def missing_key_warnings(configs: list[dict]) -> list[str]:
    return [
        f"Slot {i + 1}: `{var}`"
        for i, c in enumerate(configs)
        if (var := missing_key_for(c[CMP_KEY_PROVIDER]))
    ]


def missing_key_notice(configs: list[dict], *, block: bool) -> None:
    missing = missing_key_warnings(configs)
    if not missing:
        return
    lines = "- " + "\n- ".join(missing)
    if block:
        st.error("Missing API keys in slots — set them before running:\n\n" + lines)
        st.stop()
    st.warning("Missing API keys (those slots will fail):\n\n" + lines)

def use_cache_input(key: str, *, help: str = None) -> bool:
    return st.checkbox(
        "Use disk cache (instant re-runs)",
        value=True,
        help=help,
        key=key,
    )

def run_single(run, *, verb: str, unit: str, spinner: str,
               error_label: str, error_help: str = ""):
    initial = f"{verb} {unit}".strip()

    def _on_prog(done: int, total: int, cache_hits: int) -> None:
        progress.update(
            done, total,
            text=f"{verb} {done} / {total} {unit} ({cache_hits} cache hits)".replace("  ", " "),
        )

    t0 = time.time()
    try:
        with progress_run(initial) as progress, st.spinner(spinner):
            return run(_on_prog), time.time() - t0
    except Exception as exc:  # noqa: BLE001 — the run's one error surface
        help_md = f"\n\n{error_help}" if error_help else ""
        st.error(f"{error_label}: {exc_str(exc, bold_name=True)}{help_md}")
        st.stop()


def compare_slot_label(provider: str, model: str) -> str:
    return f"{provider}:{model}"


def fmt_elapsed(seconds: float) -> str:
    return f"{seconds:.1f} s"


def compare_slot_slug(provider: str, model: str) -> str:
    return (f"{provider}-{model}"
            .replace(":", "-").replace("/", "-")
            .replace(".", "-").replace(" ", "-"))


def quarter_progress(run, slot: int, provider: str, model: str,
                     unit: str = "segments", show_cache: bool = True, *,
                     total_slots: int):
    def _inner(done: int, total: int, cache_hits: int) -> None:
        extra = f", {cache_hits} cached" if show_cache else ""
        run.update(
            (slot - 1) * total + done, total_slots * total,
            text=f"Slot {slot}/{total_slots} — "
                 f"{compare_slot_label(provider, model)} "
                 f"({done} / {total} {unit}{extra})",
        )
    return _inner


def run_compare(configs: list[dict], slot_run, *,
                unit: str = "segments", show_cache: bool = True,
                error_payload=None) -> list[dict]:
    n = len(configs)
    results: list[dict] = []
    with progress_run(f"Slot 1/{n} starting") as outer:
        for slot_i, cfg in enumerate(configs, start=1):
            prov, mdl = cfg[CMP_KEY_PROVIDER], cfg[CMP_KEY_MODEL]
            outer.update(
                slot_i - 1, n,
                text=f"Slot {slot_i}/{n} — {compare_slot_label(prov, mdl)}",
            )
            cb = quarter_progress(outer, slot_i, prov, mdl,
                                  unit=unit, show_cache=show_cache, total_slots=n)
            t0 = time.time()
            error: str | None = None
            payload = None
            try:
                payload = slot_run(cfg, cb)
            except Exception as exc:  # noqa: BLE001 — recorded per slot
                error = exc_str(exc)
                payload = error_payload() if callable(error_payload) else error_payload
            results.append({
                CMP_KEY_PROVIDER: prov,
                CMP_KEY_MODEL:    mdl,
                CMP_KEY_RESULT:   payload,
                CMP_KEY_ELAPSED:  time.time() - t0,
                CMP_KEY_ERROR:    error,
            })
    return results


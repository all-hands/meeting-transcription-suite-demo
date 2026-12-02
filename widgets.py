from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

import demo
from native_picker import AUDIO_MEDIA_EXTS, FILTER_AUDIO, FILTER_TRANSCRIPT, available as _picker_available, pick_file
from pipeline_settings import PipelineSettings
from display_formats import exc_str
from format_converter import INPUT_UPLOAD_SUFFIXES
from processing import (
    PRESETS,
    compute_rms_envelope,
    file_probe,
)
from result_render import CELL_KEY_LABEL, CELL_KEY_VALUE, metric_row
from model_catalog import (LANG_HINT_PLACEHOLDER, WHISPER_SIZE_NAMES,
                           default_first)
from transcription_scoring import (
    score_by_transcription,
    SCORE_PARAM_MODEL_NAME,
)
from display_formats import fmt_duration

from inspect import signature


def signature_defaults(fn):
    return {p.name: p.default for p in signature(fn).parameters.values()}


def signature_default(fn, name):
    return signature(fn).parameters[name].default


DEFAULT_TS_MODEL = signature_default(score_by_transcription, SCORE_PARAM_MODEL_NAME)

SOURCE_URL = "https://github.com/all-hands/meeting-transcription-suite-demo"
_BENCH_OUT = Path(__file__).parent / "engine" / "bench_out"
RECENTS_N = 30
_TRANSCRIPT_SUFFIXES = frozenset(f".{s}" for s in INPUT_UPLOAD_SUFFIXES)
FILE_NOT_FOUND_MSG = "File not found: `{}`"
FILE_DURATION_KEY = "_file_duration"
LOAD_SAMPLE_SPINNER = "Loading sample…"
LOAD_FAIL_PREFIX = "Could not load sample: "
AUDIO_PATH_KEY = "audio_path"
DEFAULT_AUDIO_ENV = "MEETING_DEFAULT_AUDIO"
FLASH_KEY = "_flash"


@st.cache_data(show_spinner="Reading waveform (once)…")
def cached_envelope(path: str) -> tuple:
    return compute_rms_envelope(path)

def audio_path_status() -> tuple[str, str]:
    path_val = st.session_state.get(AUDIO_PATH_KEY, "").strip()
    if not path_val:
        return PATH_UNSET, path_val
    if not Path(path_val).exists():
        return PATH_MISSING, path_val
    return PATH_OK, path_val

PATH_UNSET = "unset"
PATH_MISSING = "missing"
PATH_OK = "ok"

REQUIRE_LEVEL_INFO = "info"
REQUIRE_LEVEL_WARNING = "warning"


def require_audio_file(level: str = REQUIRE_LEVEL_WARNING) -> str:
    status, path_val = audio_path_status()
    if status == PATH_UNSET:
        show = st.info if level == REQUIRE_LEVEL_INFO else st.warning
        show("No audio file selected. Set the path on the **Home** page or in the sidebar.")
        st.stop()
    if status == PATH_MISSING:
        st.error(FILE_NOT_FOUND_MSG.format(path_val))
        st.stop()
    return path_val


def preset_selectbox(label: str, *, key: str | None = None,
                     help: str | None = None) -> str:
    options = list(PRESETS.keys())
    saved = PipelineSettings.load().preset
    return pinned_selectbox(label, options, default=saved, key=key, help=help)


def pinned_index(options, default) -> int:
    return options.index(default) if default in options else 0


def pinned_selectbox(label, options, *, default, **kwargs):
    return st.selectbox(label, options, index=pinned_index(options, default),
                        **kwargs)

def model_input(label, default, *, alternates=(), help=None, key=None) -> str:
    if alternates:
        return pinned_selectbox(label, default_first(default, alternates),
                                default=default, help=help, key=key)
    default_note = f"Default: `{default}`."
    return st.text_input(label, value=default, key=key,
                         help=f"{default_note} {help}" if help else default_note)

def optional_slider(toggle_label, label, min_value, max_value, value, step,
                    *, toggle_value=False, help=None, toggle_help=None,
                    key=None):
    on = st.checkbox(toggle_label, value=toggle_value, help=toggle_help)
    value = st.slider(label, min_value, max_value, value, step,
                      disabled=not on, help=help, key=key)
    return on, (value if on else None)


def sample_rate_hz(sr) -> str:
    return f"{int(sr):,} Hz"

def audio_file_metrics(path: str, *, stop_on_error: bool = True):
    try:
        duration_s, sr, channels = file_probe(path)
    except Exception as exc:
        st.error(f"Cannot read file: {exc_str(exc)}")
        if stop_on_error:
            st.stop()
        return None
    st.session_state[FILE_DURATION_KEY] = duration_s
    size_mb = Path(path).stat().st_size / 1_048_576
    file_loaded_success(path)
    metric_row([
        {CELL_KEY_LABEL: "Duration", CELL_KEY_VALUE: fmt_duration(duration_s)},
        {CELL_KEY_LABEL: "Sample rate", CELL_KEY_VALUE: sample_rate_hz(sr)},
        {CELL_KEY_LABEL: "Channels", CELL_KEY_VALUE: "Stereo" if channels == 2 else "Mono"},
        {CELL_KEY_LABEL: "Size", CELL_KEY_VALUE: f"{size_mb:.1f} MB"},
        {CELL_KEY_LABEL: "Format", CELL_KEY_VALUE: Path(path).suffix.upper()},
    ])
    return duration_s, sr, channels

def file_loaded_success(path) -> None:
    st.success(f"✅ File loaded: `{Path(path).name}`")


def load_audio_or_stop(load, *, spinner: str = LOAD_SAMPLE_SPINNER,
                       stop: bool = True):
    try:
        with st.spinner(spinner):
            return load()
    except Exception as exc:
        st.error(f"{LOAD_FAIL_PREFIX}{exc_str(exc)}")
        if stop:
            st.stop()
        return None

RUN_FAILED = object()


def guarded_run(fn, *, spinner: str, error: str, stop: bool = False):
    try:
        with st.spinner(spinner):
            return fn()
    except Exception as exc:
        st.error(f"{error}: {exc_str(exc)}")
        if stop:
            st.stop()
        return RUN_FAILED

class progress_run:
    def __init__(self, label: str):
        self._label = label
        self.bar = None

    def __enter__(self):
        self.bar = st.progress(0.0, text=f"{self._label}…")
        return self

    def update(self, done: int, total: int, text: str | None = None):
        self.bar.progress(
            done / max(total, 1), text=text or f"{done}/{total}",
        )

    def __exit__(self, *exc):
        self.bar.progress(1.0, text=PROGRESS_DONE)
        return False


MEETING_SUITE_TITLE = "🎙 Meeting Suite"


def suite_header(title: str = MEETING_SUITE_TITLE,
                 caption: str = "local transcription") -> None:
    st.title(title)
    st.caption(caption)


def suite_page_config(title: str, icon: str = "🎙",
                      *, sidebar: str = "expanded") -> None:
    st.set_page_config(
        page_title=title,
        page_icon=icon,
        layout="wide",
        initial_sidebar_state=sidebar,
    )
    st.sidebar.caption(f"[Source code (AGPL-3.0-or-later)]({SOURCE_URL})")
    seed = os.environ.get(DEFAULT_AUDIO_ENV, "").strip()
    if seed and AUDIO_PATH_KEY not in st.session_state:
        st.session_state[AUDIO_PATH_KEY] = seed
    if demo.demo_mode():
        _demo_page_start(title)


_DEMO_TOKEN_KEY = "_demo_token"


def demo_workspace() -> dict[str, Path]:
    if _DEMO_TOKEN_KEY not in st.session_state:
        import secrets
        st.session_state[_DEMO_TOKEN_KEY] = secrets.token_hex(8)
    return demo.workspace(st.session_state[_DEMO_TOKEN_KEY])


def _demo_page_start(title: str) -> None:
    ws = demo_workspace()
    st.session_state.setdefault(AUDIO_PATH_KEY, str(ws["audio"]))
    st.info(demo.BANNER_TEXT, icon=demo.BANNER_ICON)
    note = demo.precomputed_note(title)
    if note:
        st.caption(f"{demo.BANNER_ICON} {note}")
    reason = demo.off_page_reason(title)
    if reason:
        st.title(title)
        st.warning(f"This page is off in the demo: {reason}. It works in a local "
                   "install of the suite.")
        st.stop()


def demo_replay(name: str, src) -> dict | None:
    fixture = demo.precomputed_for(name, src)
    if fixture is None:
        st.info(f"The demo has precomputed results for the fictional meeting's "
                f"diarized transcript (`{demo.precomputed(name)[demo.FIX_KEY_SOURCE]}`) only. "
                "Pick it from the recent files in the sidebar to see them.",
                icon=demo.BANNER_ICON)
    return fixture


def flash_rerun(message: str) -> None:
    st.session_state[FLASH_KEY] = message
    st.rerun()


def render_flashes() -> None:
    msg = st.session_state.pop(FLASH_KEY, None)
    if msg:
        st.success(msg)

SRC_FIELD_KEY = "src"

def stash_result(key: str, src, payload: dict) -> None:
    st.session_state[key] = {**payload, SRC_FIELD_KEY: str(src)}


def stashed_result(key: str, src) -> dict | None:
    got = st.session_state.get(key)
    return got if got and got.get(SRC_FIELD_KEY) == str(src) else None

def recent_files(directory, match, n):
    if not directory.exists():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and match(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:n]


def fan_out_warn(json_path, stem, formats, ctx: str | None = None) -> list:
    from format_converter import fan_out

    def _warn(fmt: str, exc: Exception) -> None:
        where = f" for {ctx} — " if ctx else " — "
        st.warning(f"{fmt}: conversion failed{where}"
                   f"{exc_str(exc)}")

    return fan_out(json_path, stem, formats, on_error=_warn)


def labeled_selectbox(label, items, *, label_fn, default=None, key=None,
                      help=None, disabled=False):
    options = {label_fn(it): it for it in items}
    chosen = st.selectbox(
        label, list(options), key=key, help=help, disabled=disabled,
        index=pinned_index(items, default) if default is not None else 0,
    )
    return options[chosen]


def labeled_multiselect(label, items, *, label_fn, default=(), key=None, help=None):
    options = {label_fn(it): it for it in items}
    chosen = st.multiselect(label, list(options),
                            default=[label_fn(d) for d in default],
                            key=key, help=help)
    return [options[name] for name in chosen]


WHISPER_MODELS = list(reversed(WHISPER_SIZE_NAMES))[:3]
_WHISPER_MODEL_HELP = (
    "**tiny** — fastest (~1 s/clip), rough confidence\n\n"
    "**base** — 3× slower, noticeably better confidence\n\n"
    "**small** — 6× slower, best confidence estimates"
)
WHISPER_LANGUAGE_HELP = (
    "ISO code, e.g. 'en' English, 'de' German. Leave empty for auto-detect."
)


def _seed_widget(key: str, value) -> None:
    st.session_state.setdefault(key, value)


def whisper_model_select(container, key: str, *, seed: str | None = None,
                         help: str | None = None) -> str:
    if seed is not None:
        _seed_widget(key, seed)
    return container.selectbox(
        "Whisper model", WHISPER_MODELS, key=key,
        help=help or _WHISPER_MODEL_HELP,
    )


def whisper_language_input(container, key: str | None = None, *,
                           label: str = "Language (optional)",
                           placeholder: str = LANG_HINT_PLACEHOLDER,
                           help: str | None = None,
                           seed: str | None = None) -> str | None:
    if seed is not None:
        _seed_widget(key, seed)
    return container.text_input(
        label, key=key, placeholder=placeholder,
        help=help or WHISPER_LANGUAGE_HELP,
    ).strip() or None


def score_or_error(audio, sr: int, *, language: str | None = None,
                   model_name: str = DEFAULT_TS_MODEL) -> tuple[dict | None, str | None]:
    try:
        return score_by_transcription(
            audio, sr, language=language, model_name=model_name,
        ), None
    except Exception as exc:
        return None, exc_str(exc)


PROGRESS_DONE = "Done."

def _typed_path(
    *,
    state_key: str,
    input_key: str,
    seed_default: str = "",
    label: str = "Or type path manually",
    placeholder: str = "",
    help: str | None = None,
) -> str:
    st.session_state.setdefault(
        input_key, st.session_state.get(state_key, "") or seed_default)
    typed = st.text_input(label, placeholder=placeholder,
                          key=input_key, help=help)
    if typed and not demo_path_allowed(typed):
        st.error(DEMO_PATH_REFUSED)
        return ""
    if typed:
        st.session_state[state_key] = typed
    return typed or ""


DEMO_PATH_REFUSED = ("In the demo only files in your session's folder can be used: "
                     "upload a file or pick one from the list.")


def demo_path_allowed(path: str | Path) -> bool:
    if not demo.demo_mode():
        return True
    return Path(path).resolve().is_relative_to(demo_workspace()["dir"].resolve())

def file_picker(
    *,
    label: str | None = "📂 File",
    state_key: str = AUDIO_PATH_KEY,
    filter_type: str = FILTER_AUDIO,
    placeholder: str = "/path/to/file",
    caption: str | None = None,
    help: str | None = None,
    input_key: str | None = None,
    browse_key: str | None = None,
    browse_label: str = "📂 Browse…",
    last_dir_key: str | None = None,
) -> str:
    input_key = input_key or f"{state_key}_input"
    browse_key = browse_key or f"browse_{state_key}"

    if label:
        st.subheader(label)
    if _picker_available():
        if st.button(browse_label, width="stretch", key=browse_key):
            if last_dir_key:
                start_dir = st.session_state.get(last_dir_key, "")
            else:
                current = st.session_state.get(state_key, "")
                start_dir = str(Path(current).parent) if current else ""
            picked = pick_file(start_dir, filter_type=filter_type)
            if picked:
                st.session_state[state_key] = picked
                st.session_state[input_key] = picked
                if last_dir_key:
                    st.session_state[last_dir_key] = str(Path(picked).parent)
                st.rerun()
    path = _typed_path(state_key=state_key, input_key=input_key,
                       placeholder=placeholder, help=help)
    if caption:
        st.caption(caption)
    return path


def audio_file_picker(
    *,
    label: str | None = "📂 Audio/Video file",
    input_key: str | None = None,
    browse_key: str | None = None,
) -> str:
    if demo.demo_mode():
        _demo_upload(input_key or f"{AUDIO_PATH_KEY}_input")
    return file_picker(
        label=label,
        state_key=AUDIO_PATH_KEY,
        placeholder="/path/to/meeting.wav or /path/to/recording.mp4",
        caption="Supports: " + ", ".join(AUDIO_MEDIA_EXTS),
        help="Audio is read directly (any format soundfile supports); "
             "video containers go through the transcribe CLI.",
        input_key=input_key,
        browse_key=browse_key,
    )

def _demo_upload(input_key: str) -> None:
    ws = demo_workspace()
    exts = [e.lower() for e in AUDIO_MEDIA_EXTS]
    up = st.file_uploader(f"Upload a recording (up to {demo.UPLOAD_LIMIT_MB} MB)",
                          type=exts, key=f"{input_key}_demo_upload")
    if up is not None:
        if up.size > demo.UPLOAD_LIMIT_MB * 1024 * 1024:
            st.error(f"That file is over {demo.UPLOAD_LIMIT_MB} MB.")
        else:
            dst = ws["dir"] / demo.safe_upload_name(up.name)
            if st.session_state.get(AUDIO_PATH_KEY) != str(dst):
                dst.write_bytes(up.getbuffer())
                st.session_state[AUDIO_PATH_KEY] = str(dst)
                st.session_state[input_key] = str(dst)
    if st.button("🎈 Use the fictional meeting", key=f"{input_key}_demo_reset",
                 width="stretch"):
        st.session_state[AUDIO_PATH_KEY] = str(ws["audio"])
        st.session_state[input_key] = str(ws["audio"])
        st.rerun()


def dir_picker(
    *,
    state_key: str,
    input_key: str | None = None,
    browse_key: str | None = None,
    browse_label: str = "📁 Browse…",
    input_label: str = "Or type directory manually",
    placeholder: str = "/path/to/dir",
    help: str | None = None,
    default: str = "",
) -> str:
    from native_picker import pick_dir
    input_key = input_key or f"{state_key}_input"
    browse_key = browse_key or f"browse_{state_key}"

    if _picker_available():
        if st.button(browse_label, width="stretch", key=browse_key):
            current = st.session_state.get(state_key, "")
            picked = pick_dir(str(Path(current).parent) if current else "")
            if picked:
                st.session_state[state_key] = picked
                st.session_state[input_key] = picked
                st.rerun()
    return _typed_path(state_key=state_key, input_key=input_key,
                       seed_default=default, label=input_label,
                       placeholder=placeholder, help=help)

TRANSCRIPT_PATH_PLACEHOLDER = "/path/to/transcript.txt"

def transcript_file_picker(
    *,
    state_key: str,
    label: str = "Transcript file",
    placeholder: str = TRANSCRIPT_PATH_PLACEHOLDER,
    help: str | None = None,
    input_key: str | None = None,
    browse_key: str | None = None,
) -> str:
    input_key = input_key or f"{state_key}_input"
    last_dir_key = f"{state_key}_last_dir"
    recents_dir, recents_label = _BENCH_OUT, "the output folder"
    if demo.demo_mode():
        ws = demo_workspace()
        st.session_state.setdefault(state_key, str(ws["diarized"]))
        recents_dir, recents_label = ws["dir"], "this demo session"
    st.session_state.setdefault(last_dir_key, str(recents_dir))

    typed = file_picker(
        label=label,
        state_key=state_key,
        filter_type=FILTER_TRANSCRIPT,
        placeholder=placeholder,
        help=help,
        input_key=input_key,
        browse_key=browse_key,
        last_dir_key=last_dir_key,
    )

    st.divider()
    with st.expander(f"Recent transcripts in {recents_label}", expanded=False):
        if recents_dir.exists():
            recent = recent_files(
                recents_dir,
                lambda p: not p.name.startswith(".") and p.suffix.lower() in _TRANSCRIPT_SUFFIXES,
                RECENTS_N,
            )
            for p in recent[:RECENTS_N]:
                st.button(p.name, key=f"{state_key}_recent_{p.name}", width="stretch",
                          on_click=_pick_recent, args=(state_key, input_key, str(p)))
        else:
            st.caption(f"No transcripts in {recents_label} yet.")
    return typed or ""


def _pick_recent(state_key: str, input_key: str, path: str) -> None:
    st.session_state[state_key] = path
    st.session_state[input_key] = path


def dep_gate(ok: bool, *, message: str, install: str | None = None, fatal: bool = False) -> bool:
    if ok:
        return True
    banner, mark = (st.error, "❌") if fatal else (st.warning, "⚠️")
    banner(f"{mark} {message}")
    if install:
        st.code(install, language="bash")
    if fatal:
        st.stop()
    return False


def key_input(label: str, env_var: str, session_key: str, widget_key: str,
              help: str | None = None, disabled: bool = False) -> str:
    api_key = st.text_input(
        label,
        value=st.session_state.get(session_key, ""),
        type="password",
        key=widget_key,
        help=help,
        disabled=disabled,
    )
    st.session_state[session_key] = api_key
    env_key = os.environ.get(env_var, "")
    if env_key and not api_key:
        st.caption(f"Using the server's key from `{env_var}`. "
                   "Type a key to override it for this session.")
    return api_key or env_key

def hf_token_input(widget_key: str, *, help: str | None = None,
                   disabled: bool = False) -> str:
    return key_input("HuggingFace token", "HF_TOKEN", "hf_token", widget_key,
                     help=help, disabled=disabled)

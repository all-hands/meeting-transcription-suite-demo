import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import platformdirs
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from format_converter import (
    WAV_MIME,
    format_timestamp,
    word_count,
)
from display_formats import fmt_duration
from widgets import hf_token_input
from widgets import suite_page_config
from chart_kit import LIVE_CYAN

suite_page_config("Live Transcription", "🎙️", sidebar="collapsed")

from live_view import (
    CSS_IDLE_PILL, CSS_LIVE_PILL, CSS_VU_FILL, CSS_VU_TRACK,
    render_final_view, render_live_terminal, save_session, waveform_chart,
)
from live_health import health_notes, oom_advice
from mic_test import (MT_KEY_ALL_SILENT, MT_KEY_BEST_CH,
                      MT_KEY_FALLBACK_WARN, MT_KEY_HINT, MT_KEY_ITEMS,
                      MT_KEY_SILENT_MSG, analyze_test_sample)
from live_backends import (
    LIVE_BACKENDS, LIVE_BACKEND_FW,
    LIVE_LANG_CODES, QWEN_ASR_LABEL,
    DEFAULT_LANGUAGE, LANG_AUTO,
    CATALOG_BACKEND, CATALOG_MODEL, CATALOG_LABEL, CATALOG_NOTE,
    adapter_for, build_model_catalog, reports_word_timestamps,
)
from live_asr import (
    PYANNOTE_OK, SOUNDDEVICE_OK,
    SOUNDDEVICE_PIP_INSTALL,
    CHANNEL_CAP, CLIP_MODES, DEFAULT_BEAM_SIZE, DEFAULT_CHUNK_DURATION,
    DEFAULT_CHUNK_OVERLAP_S, DEFAULT_MIC_GAIN_DB, DEFAULT_VAD_FILTER,
    DEFAULT_VAD_MIN_SILENCE_MS, MIN_CHUNK_DURATION, OVERLAP_FRACTION,
    TEST_SAMPLE_DURATION_S, VU_FULL_SCALE,
    LiveTranscriber,
    apply_gain, db_to_linear, get_input_devices,
    device_unavailable, record_test_sample,
    run_post_hoc_diarization,
    DEV_KEY_CHANNELS, DEV_KEY_HOSTAPI, DEV_KEY_ID, DEV_KEY_IS_RAW_HW,
    DEV_KEY_IS_SHARED, DEV_KEY_NAME, DEV_KEY_SAMPLE_RATE,
)
from display_formats import exc_str
from processing import free_model_memory, to_wav_bytes
from model_catalog import (DIAR_BACKEND_PYANNOTE, FW_PIP_INSTALL,
                           TIMESTAMP_FMT_COMPACT, default_diar_model,
                           default_first)

from widgets import (
    DEFAULT_TS_MODEL,
    dep_gate,
    labeled_selectbox,
    sample_rate_hz,
    suite_header,
)
from result_render import (
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    CELL_KEY_HELP,
    metric_row,
)


with st.sidebar:
    suite_header("🎙️ Live", "Real-time transcription")

    st.markdown("**Status**")
    _rows = [
        f"- sounddevice: {'✅' if SOUNDDEVICE_OK else '❌'}",
        *(
            f"- {a.label}: {'✅' if a.available else a.missing_glyph}"
            for a in LIVE_BACKENDS.values()
        ),
        f"- pyannote: {'✅' if PYANNOTE_OK else '⚪'}",
    ]
    st.markdown("\n".join(_rows))


dep_gate(
    SOUNDDEVICE_OK,
    message="`sounddevice` is not installed.",
    install=SOUNDDEVICE_PIP_INSTALL,
    fatal=True,
)

dep_gate(
    any(a.available for a in LIVE_BACKENDS.values()),
    message="No ASR backend available.",
    install=FW_PIP_INSTALL,
    fatal=True,
)


KEY_TRANSCRIBER = "live_transcriber"
KEY_SEGMENTS = "live_segments"
KEY_IS_RECORDING = "is_recording"
KEY_IS_PAUSED = "is_paused"
KEY_MIC_TEST = "mic_test_audio"
KEY_FINAL_AUDIO = "final_audio"
KEY_SAVED_DIR = "live_saved_dir"
KEY_MIC_GAIN_DB = "mic_gain_db"
KEY_CHUNKS_DIR = "save_chunks_dir"
DEFAULT_CHUNKS_DIR = os.path.join(
    platformdirs.user_cache_dir("transcribe_meeting"), "live_chunks")
KEY_ENABLE_SPEAKERS = "enable_speakers"
KEY_LANGUAGE = "live_language"
SPK_HINT_AUTO = "auto"

header_left, header_right = st.columns([5, 1])
with header_left:
    st.title("🎙️ Live Transcription")
    st.caption("Real-time speech-to-text · streaming · optional speaker tracking")
with header_right:
    if st.session_state.get(KEY_IS_RECORDING):
        pill = "⏸ paused" if st.session_state.get(KEY_IS_PAUSED) else "REC"
        css = CSS_IDLE_PILL if st.session_state.get(KEY_IS_PAUSED) else CSS_LIVE_PILL
        st.markdown(f'<div class="{css}">{pill}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="{CSS_IDLE_PILL}">idle</div>', unsafe_allow_html=True)


st.session_state.setdefault(KEY_TRANSCRIBER, None)
st.session_state.setdefault(KEY_SEGMENTS, [])
st.session_state.setdefault(KEY_IS_RECORDING, False)
st.session_state.setdefault(KEY_IS_PAUSED, False)
st.session_state.setdefault(KEY_MIC_TEST, None)
st.session_state.setdefault(KEY_FINAL_AUDIO, None)
st.session_state.setdefault(KEY_SAVED_DIR, None)


def _shutdown_transcriber() -> None:
    t: Optional[LiveTranscriber] = st.session_state.get(KEY_TRANSCRIBER)
    if t is not None:
        t.shutdown()
        st.session_state[KEY_TRANSCRIBER] = None
    free_model_memory()


devices = get_input_devices()
if not devices:
    st.error("No audio input devices found.")
    st.stop()

settings_disabled = st.session_state[KEY_IS_RECORDING]

st.subheader("🎤  Microphone")

col_dev, col_test = st.columns([3, 1])


def _device_label(d: dict) -> str:
    if d[DEV_KEY_IS_SHARED]:
        marker = "🟢 shared"
    elif d[DEV_KEY_IS_RAW_HW]:
        marker = "🔒 exclusive (raw hw)"
    else:
        marker = d[DEV_KEY_HOSTAPI]
    return (
        f"{d[DEV_KEY_NAME]}  ·  {marker}  ·  ch={d[DEV_KEY_CHANNELS]}  ·  "
        f"{sample_rate_hz(d[DEV_KEY_SAMPLE_RATE])}"
    )


with col_dev:
    selected_device = labeled_selectbox(
        "Input device", devices,
        label_fn=_device_label, key="input_device",
        disabled=settings_disabled,
        help=(
            "🟢 **shared** entries (pulse / pipewire / default) route through your "
            "system audio server and play nicely with other apps.\n\n"
            "🔒 **exclusive** entries (`hw:…`) grab the device directly — they fail "
            "if PulseAudio/PipeWire or any other app is already using it. Pick the "
            "shared entry for your audio interface unless you specifically need raw access."
        ),
    )
selected_device_id = selected_device[DEV_KEY_ID]
if selected_device[DEV_KEY_IS_RAW_HW]:
    st.caption(
        "⚠️ Raw ALSA hw device — needs an exclusive lock. If opening fails, "
        "the page will auto-retry on the system default (shared) device."
    )
with col_test:
    st.write("")
    st.write("")
    test_clicked = st.button(f"🎚️  Test mic ({fmt_duration(TEST_SAMPLE_DURATION_S)})", width="stretch",
        disabled=settings_disabled,
    help=f"Record {fmt_duration(TEST_SAMPLE_DURATION_S)} and show the waveform to verify the device works.",)

metric_row([
    {CELL_KEY_LABEL: "Device ID", CELL_KEY_VALUE: selected_device[DEV_KEY_ID]},
    {CELL_KEY_LABEL: "Channels", CELL_KEY_VALUE: selected_device[DEV_KEY_CHANNELS]},
    {CELL_KEY_LABEL: "Native sample rate", CELL_KEY_VALUE: sample_rate_hz(selected_device[DEV_KEY_SAMPLE_RATE])},
])
n_ch = max(1, min(int(selected_device[DEV_KEY_CHANNELS]), CHANNEL_CAP))
mic_input_channel = st.selectbox(
    "Mic input channel",
    list(range(1, n_ch + 1)),
    index=0,
    key=f"mic_input_channel_{selected_device[DEV_KEY_ID]}",
    help=(
        "Which physical input channel of the device carries your mic. "
        "If your interface has several inputs, pick the one your mic is plugged into. "
        "Run **Test mic** above — channels with signal are flagged ⭐."
    ),
    disabled=settings_disabled,
)

col_g, col_c = st.columns([2, 1])
with col_g:
    mic_gain_db = st.slider(
        "Microphone gain (dB)",
        min_value=-12.0,
        max_value=30.0,
        value=float(st.session_state.get(KEY_MIC_GAIN_DB, DEFAULT_MIC_GAIN_DB)),
        step=1.0,
        key=KEY_MIC_GAIN_DB,
        help="Linear gain applied to captured audio. +6 dB doubles amplitude.",
    )
with col_c:
    clip_mode = st.selectbox(
        "Post-gain clip",
        list(CLIP_MODES),
        index=0,
        key="clip_mode",
        help=(
            "What to do with samples that exceed ±1 after gain.\n\n"
            "• **hard** — clamp to ±1 (default; introduces digital distortion above unity).\n"
            "• **soft** — `tanh` saturation; preserves dynamics under heavy gain.\n"
            "• **off** — let the signal through unclipped (some downstream models tolerate it)."
        ),
    )
gain_linear = db_to_linear(mic_gain_db)
st.caption(f"Linear multiplier: ×{gain_linear:.2f}")

if test_clicked:
    _shutdown_transcriber()

    with st.spinner(f"🎙️ Recording {fmt_duration(TEST_SAMPLE_DURATION_S)} — speak now…"):
        try:
            audio_2d, sr, used_device_id = record_test_sample(selected_device_id)
            st.session_state[KEY_MIC_TEST] = (audio_2d, sr, used_device_id, selected_device_id)
        except Exception as e:
            msg = exc_str(e)
            if device_unavailable(msg):
                st.error(
                    "❌ Device unavailable — another process has the mic locked.\n\n"
                    "Common causes:\n"
                    "1. A browser tab or another app (Zoom, Discord) still using the mic — close it.\n"
                    "2. PulseAudio/PipeWire stuck on a previous stream — try unplugging and replugging the USB device, or run `pulseaudio -k` / `systemctl --user restart pipewire`.\n"
                    "3. The selected device disappeared (e.g. unplugged USB interface) — refresh the page and pick the device again.\n\n"
                    f"Underlying error: `{msg}`"
                )
            else:
                st.error(f"Test failed: {msg}")
            st.session_state[KEY_MIC_TEST] = None

test_data = st.session_state[KEY_MIC_TEST]
if test_data is not None and len(test_data[0]) > 0:
    audio_2d, sr, used_device_id, tested_device_id = test_data
    if audio_2d.ndim == 1:
        audio_2d = audio_2d.reshape(-1, 1)

    mt = analyze_test_sample(
        audio_2d, used_device_id=used_device_id,
        selected_device_id=tested_device_id, devices=devices,
    )
    if mt[MT_KEY_FALLBACK_WARN]:
        st.warning(mt[MT_KEY_FALLBACK_WARN])

    st.markdown("##### Mic test result — per channel")
    if mt[MT_KEY_ITEMS]:
        metric_row(mt[MT_KEY_ITEMS])
    else:
        st.columns(1)

    if mt[MT_KEY_ALL_SILENT]:
        st.error(mt[MT_KEY_SILENT_MSG])
    elif mt[MT_KEY_HINT]:
        st.info(mt[MT_KEY_HINT])

    metric_row([
        {CELL_KEY_LABEL: "Captured at", CELL_KEY_VALUE: sample_rate_hz(sr)},
        {CELL_KEY_LABEL: "Used device id", CELL_KEY_VALUE: used_device_id},
    ])

    best_ch = mt[MT_KEY_BEST_CH]

    display = audio_2d[:, best_ch].astype(np.float32)
    display = apply_gain(display, gain_linear, clip_mode)

    chart = waveform_chart(display, sample_rate=sr, color=LIVE_CYAN)
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    st.caption(f"Waveform shown: channel {best_ch + 1} (post gain + clip)")

    st.audio(to_wav_bytes(display, sr), format=WAV_MIME)

st.divider()


st.subheader("🧠  Transcription")

catalog = build_model_catalog()
if not catalog:
    st.error("No ASR backend available.")
    st.stop()

col_m, col_l = st.columns([2, 1])
with col_m:
    sel_model = labeled_selectbox(
        "Model",
        catalog,
        label_fn=lambda e: f"{e[CATALOG_LABEL]}  —  {e[CATALOG_NOTE]}",
        default=(LIVE_BACKEND_FW, DEFAULT_TS_MODEL),
        key="model_choice",
        disabled=settings_disabled,
        help="Backend + model in one selector. Smaller models = lower latency.",
    )
with col_l:
    lang_options = ((LANG_AUTO, *LIVE_LANG_CODES)
                    if adapter_for(sel_model[CATALOG_BACKEND]).supports_auto_language
                    else LIVE_LANG_CODES)
    language = st.selectbox(
        "Language",
        default_first(DEFAULT_LANGUAGE, lang_options),
        key=KEY_LANGUAGE,
        help="'auto' is slower (per-chunk language detection). Offered only by the "
             "backends that detect the language themselves.",
        disabled=settings_disabled,
    )

backend, model = sel_model[CATALOG_BACKEND], sel_model[CATALOG_MODEL]

col_chunk, col_vad = st.columns([2, 1])
chunk_help = (
    "How much audio is buffered before each transcription pass.\n\n"
    f"Whisper / {QWEN_ASR_LABEL} were trained on 30 s clips and degrade sharply "
    "below ~3 s. 4–6 s is the sweet spot for low latency. Bump to "
    "**30 s** for the most accurate results — text appears every 30 s "
    "instead of every few seconds, but each pass uses the model's full "
    "trained context window."
)
if reports_word_timestamps(adapter_for(backend)):
    chunk_help += (
        f"\n\nWith {backend}, each pass also re-hears up to "
        f"{OVERLAP_FRACTION:.0%} of a chunk (at most {DEFAULT_CHUNK_OVERLAP_S:g} s) "
        "after the last word it wrote, so a word cut at the chunk edge is "
        "transcribed whole by the next pass; that costs up to "
        f"{OVERLAP_FRACTION:.0%} more decoding."
    )
with col_chunk:
    chunk_duration = st.slider(
        "Chunk duration (seconds)",
        min_value=MIN_CHUNK_DURATION, max_value=60.0, value=DEFAULT_CHUNK_DURATION, step=0.5,
        key="chunk_duration_v2",
        help=chunk_help,
        disabled=settings_disabled,
    )
with col_vad:
    st.write("")
    st.write("")
    vad_supported = adapter_for(backend).supports_vad
    vad_filter = st.checkbox(
        "VAD filter",
        value=DEFAULT_VAD_FILTER,
        key="vad_filter",
        help=(
            f"Trims silence inside each chunk before sending it to {LIVE_BACKEND_FW} "
            "(other backends ignore it). Off by default. "
            "Turn it on if you get text hallucinated from background noise."
            if vad_supported else
            f"{backend} ignores the VAD filter: only {LIVE_BACKEND_FW} reads it."
        ),
        disabled=settings_disabled or not vad_supported,
    )
    vad_active = vad_filter and vad_supported

with st.expander("🔧  Advanced ASR settings", expanded=False):
    col_vms, col_bs = st.columns(2)
    with col_vms:
        vad_min_silence_ms = st.slider(
            "VAD min silence (ms)",
            min_value=100, max_value=2000, value=DEFAULT_VAD_MIN_SILENCE_MS, step=50,
            key="vad_min_silence_ms",
            help=(
                "Minimum gap (in ms) treated as silence by the VAD filter. "
                "Lower = more aggressive trimming, higher = more permissive. "
                "Only applies when VAD filter is ON."
            ),
            disabled=settings_disabled or not vad_active,
        )
    with col_bs:
        beam_size = st.slider(
            f"Beam size ({LIVE_BACKEND_FW})",
            min_value=1, max_value=5, value=DEFAULT_BEAM_SIZE, step=1,
            key="beam_size",
            help=(
                "Whisper decoding beam width. 1 = greedy (fastest), 5 = best "
                f"accuracy but ~3-5× slower. Only applies to {LIVE_BACKEND_FW}."
            ),
            disabled=settings_disabled or backend != LIVE_BACKEND_FW,
        )

    save_chunks = st.checkbox(
        "Save each chunk to disk (debug)",
        value=False,
        key="save_chunks",
        help=(
            f"Writes every recorded chunk as a {LiveTranscriber.TARGET_SAMPLE_RATE // 1000}-kHz mono WAV under the path "
            "below. Useful for verifying the mic is actually capturing audio "
            "(open the files in any audio player) and for diagnosing why the "
            "ASR misses content."
        ),
        disabled=settings_disabled,
    )
    save_chunks_dir = st.text_input(
        "Chunks directory",
        value=st.session_state.get(KEY_CHUNKS_DIR, DEFAULT_CHUNKS_DIR),
        key=KEY_CHUNKS_DIR,
        disabled=settings_disabled or not save_chunks,
    )

_note = adapter_for(backend).download_note
if _note:
    st.caption(_note)

st.divider()


st.subheader("👥  Speakers")

enable_speakers = st.checkbox(
    "Identify speakers after stopping (post-hoc diarization)",
    value=False,
    key=KEY_ENABLE_SPEAKERS,
    help=(
        f"Runs `{default_diar_model(DIAR_BACKEND_PYANNOTE)}` on the full recording when "
        "you click Stop, then assigns each transcript segment to a speaker by time "
        "overlap. Live transcription is unaffected."
    ),
    disabled=settings_disabled,
)

enable_speakers = dep_gate(
    PYANNOTE_OK,
    message="`pyannote.audio` is not installed — speaker labelling will be skipped.",
) and enable_speakers

hf_token: Optional[str] = None
num_speakers_hint: Optional[int] = None
if enable_speakers:
    col_t, col_n = st.columns([3, 1])
    with col_t:
        hf_token = hf_token_input(
            "hf_token_live",
            help=f"Required to download {default_diar_model(DIAR_BACKEND_PYANNOTE)}.",
            disabled=settings_disabled,
        )
    with col_n:
        n_spk_choice = st.selectbox(
            "# speakers",
            [SPK_HINT_AUTO, 1, 2, 3, 4, 5, 6, 7, 8],
            index=0,
            key="num_speakers_hint",
            help="Hint to the diarization pipeline. 'auto' lets it decide.",
            disabled=settings_disabled,
        )
        if n_spk_choice != SPK_HINT_AUTO:
            num_speakers_hint = int(n_spk_choice)
elif not PYANNOTE_OK:
    st.caption("Install `pyannote.audio` to enable speaker identification.")

save_wav = st.checkbox(
    "Also auto-save the .wav recording on Stop",
    value=False,
    key="auto_save_wav",
    help=(
        "Transcripts are always auto-saved under live_sessions/<timestamp>/ "
        "in the repo root when you click Stop (.json + .txt); tick this to "
        "write the recorded audio alongside. The directory shows next to the "
        "download buttons."
    ),
    disabled=settings_disabled,
)


st.divider()

ctrl_start, ctrl_pause, ctrl_stop, ctrl_clear = st.columns([2, 1, 1, 1])
with ctrl_start:
    start_clicked = st.button("🔴  Start recording",
    type="primary", width="stretch", disabled=st.session_state[KEY_IS_RECORDING],)
with ctrl_pause:
    pause_clicked = st.button(
        "▶️  Resume" if st.session_state[KEY_IS_PAUSED] else "⏸  Pause",
        width="stretch", disabled=not st.session_state[KEY_IS_RECORDING],
        help="Stop the capture but keep the session: models stay loaded and Resume continues the same transcript.")
with ctrl_stop:
    stop_clicked = st.button("⏹  Stop", width="stretch", disabled=not st.session_state[KEY_IS_RECORDING],)
with ctrl_clear:
    clear_clicked = st.button("🗑  Clear", width="stretch", disabled=st.session_state[KEY_IS_RECORDING],)


if start_clicked and not st.session_state[KEY_IS_RECORDING]:
    st.session_state[KEY_SEGMENTS] = []
    st.session_state[KEY_FINAL_AUDIO] = None
    st.session_state[KEY_IS_PAUSED] = False

    _shutdown_transcriber()

    t = LiveTranscriber(
        model_name=model,
        backend=backend,
        language=language,
        device_id=selected_device_id,
        chunk_duration=chunk_duration,
        vad_filter=vad_active,
        vad_min_silence_ms=vad_min_silence_ms,
        beam_size=beam_size,
        clip_mode=clip_mode,
        input_channel=mic_input_channel - 1,
        save_chunks_dir=save_chunks_dir if save_chunks else None,
    )
    t.gain_linear = db_to_linear(st.session_state.get(KEY_MIC_GAIN_DB, DEFAULT_MIC_GAIN_DB))
    try:
        with st.spinner("Loading models…"):
            t.start()
    except Exception as e:
        msg = exc_str(e)
        is_oom = "out of memory" in msg.lower() or "OutOfMemoryError" in msg
        try:
            t.cleanup()
        except Exception:
            pass
        free_model_memory()
        if is_oom:
            st.error(oom_advice(model, msg))
        else:
            st.error(f"Failed to start: {msg}")
        st.stop()
    st.session_state[KEY_TRANSCRIBER] = t
    st.session_state[KEY_IS_RECORDING] = True
    st.rerun()

if pause_clicked and st.session_state[KEY_IS_RECORDING]:
    t = st.session_state[KEY_TRANSCRIBER]
    if st.session_state[KEY_IS_PAUSED]:
        try:
            with st.spinner("Reopening capture…"):
                t.resume()
            st.session_state[KEY_IS_PAUSED] = False
        except Exception as e:
            st.error(
                f"Failed to resume: {exc_str(e)} — the session stays paused; "
                "click Stop to keep what was captured.")
    else:
        t.pause()
        st.session_state[KEY_IS_PAUSED] = True
    st.rerun()

if stop_clicked and st.session_state[KEY_IS_RECORDING]:
    if st.session_state[KEY_TRANSCRIBER]:
        t = st.session_state[KEY_TRANSCRIBER]
        with st.spinner("Finishing final chunk…"):
            segments, full_audio, capture_sr = t.shutdown()
        if not t.cleaned_up:
            st.warning(
                "⚠️ Transcription thread did not finish in time — "
                "skipping model cleanup to avoid corrupting the final chunk."
            )
        st.session_state[KEY_FINAL_AUDIO] = (full_audio, capture_sr)
        st.session_state[KEY_TRANSCRIBER] = None

        if enable_speakers and PYANNOTE_OK and len(full_audio) > 0 and segments:
            try:
                with st.spinner("👥 Identifying speakers (post-hoc diarization)…"):
                    segments = run_post_hoc_diarization(
                        full_audio, capture_sr, segments,
                        hf_token=hf_token or "",
                        num_speakers=num_speakers_hint,
                    )
            except Exception as e:
                st.error(f"Speaker diarization failed: {exc_str(e)}")

        st.session_state[KEY_SEGMENTS] = segments

        try:
            out_dir = (Path(__file__).parent.parent / "live_sessions"
                       / datetime.now().strftime(TIMESTAMP_FMT_COMPACT))
            save_session(out_dir, segments, st.session_state[KEY_FINAL_AUDIO],
                         include_wav=save_wav)
            st.session_state[KEY_SAVED_DIR] = str(out_dir)
        except Exception as e:
            st.session_state[KEY_SAVED_DIR] = None
            st.error(f"Auto-save failed: {exc_str(e)}")
    free_model_memory()
    st.session_state[KEY_IS_RECORDING] = False
    st.session_state[KEY_IS_PAUSED] = False
    st.rerun()

if clear_clicked:
    _shutdown_transcriber()
    st.session_state[KEY_SEGMENTS] = []
    st.session_state[KEY_FINAL_AUDIO] = None
    st.session_state[KEY_IS_RECORDING] = False
    st.session_state[KEY_IS_PAUSED] = False
    st.rerun()


@st.fragment(run_every="0.4s")
def live_dashboard():
    if not st.session_state.get(KEY_IS_RECORDING):
        return
    transcriber: Optional[LiveTranscriber] = st.session_state.get(KEY_TRANSCRIBER)
    if transcriber is None:
        return

    transcriber.gain_linear = db_to_linear(st.session_state.get(KEY_MIC_GAIN_DB, DEFAULT_MIC_GAIN_DB))

    new = transcriber.get_new_segments()
    if new:
        st.session_state[KEY_SEGMENTS].extend(new)

    segs = st.session_state[KEY_SEGMENTS]
    elapsed = transcriber.elapsed_seconds()
    words = word_count(segs)

    st.markdown("### 📡 Live")

    for _level, _msg in health_notes(transcriber):
        getattr(st, _level)(_msg)

    metric_row([
        {CELL_KEY_LABEL: "Elapsed", CELL_KEY_VALUE: format_timestamp(elapsed)},
        {CELL_KEY_LABEL: "Segments", CELL_KEY_VALUE: len(segs)},
        {CELL_KEY_LABEL: "Words", CELL_KEY_VALUE: words},
        {
            CELL_KEY_LABEL: "Speakers",
            CELL_KEY_VALUE: "after stop" if st.session_state.get(KEY_ENABLE_SPEAKERS) else "—",
            CELL_KEY_HELP: "Speakers are identified post-hoc when you click Stop.",
        },
    ])

    level = transcriber.last_audio_level
    pct = min(100, int(level / VU_FULL_SCALE * 100))
    st.markdown(
        f'<div class="{CSS_VU_TRACK}"><div class="{CSS_VU_FILL}" style="width:{pct}%;"></div></div>',
        unsafe_allow_html=True,
    )

    recent = transcriber.get_recent_audio()
    if len(recent) > 0:
        chart = waveform_chart(recent, sample_rate=transcriber.capture_sample_rate,
                               height=110, color=LIVE_CYAN)
        if chart is not None:
            st.altair_chart(chart, width="stretch")

    st.markdown("##### Transcript")
    render_live_terminal(segs)


if st.session_state[KEY_IS_RECORDING]:
    live_dashboard()


elif st.session_state[KEY_SEGMENTS]:
    render_final_view(st.session_state[KEY_SEGMENTS],
                      st.session_state[KEY_FINAL_AUDIO],
                      st.session_state[KEY_SAVED_DIR])


else:
    st.info(
        "👆 Configure the microphone above (try **Test mic** first) and click "
        "**Start recording** when you're ready."
    )
    with st.expander("🎤 All detected input devices", expanded=False):
        import pandas as pd
        st.dataframe(pd.DataFrame(devices), width="stretch", hide_index=True)

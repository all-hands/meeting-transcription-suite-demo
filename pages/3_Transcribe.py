import glob
import io
import json
import sys
import zipfile
import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
import engine_bridge
engine_bridge.require_engine("Transcribe", "📝")
from processing import (
    TRANSCRIBE_CLI,
    TranscribeSpec,
    TSPEC_KEY_BACKEND,
    TSPEC_KEY_VAD_MIN_DUR_OFF,
    TSPEC_KEY_VAD_MIN_DUR_ON,
    CLUST_THRESHOLD_DEFAULT,
    MIN_CLUSTER_SIZE_DEFAULT,
    run_accepted,
    run_cli,
)
import demo
from model_catalog import (
    TIMESTAMP_FMT,
    CLI_BACKENDS,
    CLI_BACKEND_FW,
    default_diar_model,
    DIAR_BACKEND_PYANNOTE, DIAR_BACKEND_WHISPERX,
    DIAR_MODEL_DEFAULTS, LEADERBOARD_SNAPSHOT,
)
from asr_catalog import (
    TAB_KEY_CODE, TAB_KEY_NOTE, TAB_KEY_TITLE,
    PICK_KEY_ALTERNATES, PICK_KEY_DEFAULT, PICK_KEY_HELP, PICK_KEY_LABEL,
    backend_help, comparison_rows, default_model_inputs, install_tabs,
    installed_backends,
    model_input_warning, model_picker_spec,
)
from native_picker import available as picker_available, pick_files, FILTER_AUDIO
from format_converter import JSON_FORMAT, OUTPUT_EXTENSIONS, PRIMARY_OUTPUT_EXT, DEFAULT_OUTPUT_EXT, SRT_FORMAT, TXT_FORMAT, VTT_FORMAT, format_mime
from format_variants import FMT_KEY_NAME, FORMAT_INFO
from pipeline_settings import PipelineSettings
from widgets import DEMO_PATH_REFUSED, demo_path_allowed, hf_token_input
from widgets import (
    AUDIO_PATH_KEY,
    FILE_NOT_FOUND_MSG,
    PATH_OK,
    PATH_UNSET,
    audio_file_picker,
    audio_path_status,
    dir_picker,
    fan_out_warn,
    file_loaded_success,
    labeled_selectbox,
    model_input,
    optional_slider,
    pinned_selectbox,
    progress_run,
    recent_files,
    signature_defaults,
    stash_result,
    stashed_result,
    suite_header,
    suite_page_config,
    whisper_language_input,
)
from run_log import VisibleLog, estimate_from_log, stream_cli
from result_render import (
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    DL_ARROW,
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    DL_KEY_TYPE,
    download_row,
    metric_row,
    single_run_results,
)

suite_page_config("Transcribe", "📝")

_SPEC_DEFAULTS = signature_defaults(TranscribeSpec)

_BATCH_PATHS_KEY = "batch_paths_text"
_SINGLE_RUN_KEY = "_single_run"
_SINGLE_RUN_FILES = "files"
_ESTIMATE_KEY = "_wait_estimate"
_ESTIMATE_LINE = "line"
_REGEN_STEM_KEY = "_regen_output_stem"
_STEM_FOR_KEY = "_output_stem_for"
_STEM_WIDGET_KEY = "output_stem_single"
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"
ROW_FILE   = "file"
ROW_STATUS = "status"
ROW_OUTPUT = "output"
ROW_ERROR  = "error"

_DIAR_LABELS = {
    DIAR_BACKEND_WHISPERX: "WhisperX (Word-aligned pyannote)",
    DIAR_BACKEND_PYANNOTE: "Legacy Pyannote (Time-aligned)",
}

_FMT_HELP = {
    f".{TXT_FORMAT}": "timestamped text (human readable)",
    f".{SRT_FORMAT}": "subtitles (video editors, VLC)",
    f".{VTT_FORMAT}": "WebVTT (HTML5 video, YouTube)",
    f".{JSON_FORMAT}": "structured data (programmatic)",
}


with st.sidebar:
    suite_header()

    audio_file_picker()

    st.divider()
    st.caption("Preprocessing settings carry over from **Preprocessing Lab** ←")


st.title("📝 Transcribe")
st.caption(
    "Configure · generate command · run with live output streaming · "
    "download the transcript"
)

with st.expander("📊 Model comparison — Open ASR Leaderboard 2026", expanded=False):
    import pandas as pd
    model_df = pd.DataFrame(comparison_rows())
    st.dataframe(model_df, width="stretch", hide_index=True)
    st.caption(
        "Source: [northflank.com/blog — Best open source STT 2026]"
        "(https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks) · "
        "RTFx = seconds of audio processed per second of compute · "
        f"figures as of {LEADERBOARD_SNAPSHOT}, not refreshed automatically"
    )

    st.subheader("⚙️ Installation commands")
    tabs = st.tabs([t[TAB_KEY_TITLE] for t in install_tabs()])
    for tab, payload in zip(tabs, install_tabs()):
        with tab:
            st.markdown(payload[TAB_KEY_NOTE])
            st.code(payload[TAB_KEY_CODE], language="bash")

if not TRANSCRIBE_CLI.exists():
    st.error(
        f"CLI script not found: `{TRANSCRIBE_CLI}`\n\n"
        f"Make sure `{TRANSCRIBE_CLI.relative_to(TRANSCRIBE_CLI.parents[1])}` is in the parent folder."
    )
    st.stop()


_settings          = PipelineSettings.load()
chosen_preset       = _settings.preset
chosen_preset_steps = _settings.steps
params              = _settings.merged_params()
if chosen_preset:
    st.info(
        f"Preprocessing preset from Lab: **{chosen_preset}** · "
        "change in **Preprocessing Lab** if needed."
    )


st.subheader("Transcription settings")

col_asr, col_spk, col_lang = st.columns(3)

with col_asr:
    _backends = installed_backends()
    _demo_runs = demo.transcribe_runs() if demo.demo_mode() else {}
    if demo.demo_mode():
        _replayable = {r[demo.FIX_KEY_BACKEND] for r in _demo_runs.values()}
        _backends = [b for b in CLI_BACKENDS if b in _replayable]
    if not _backends:
        st.error("No ASR backend package is installed. Install one from the "
                 "**Install** tabs below (faster-whisper is the lightest).")
        _backends = [CLI_BACKEND_FW] if demo.demo_mode() else list(CLI_BACKENDS)
    backend = pinned_selectbox(
        "ASR backend",
        _backends,
        default=_SPEC_DEFAULTS[TSPEC_KEY_BACKEND],
        help=backend_help(),
    )
    model_choices = default_model_inputs()
    picker = model_picker_spec(backend)
    if demo.demo_mode() and picker is not None:
        _models = [m for m in dict.fromkeys(
            [picker[PICK_KEY_DEFAULT], *picker[PICK_KEY_ALTERNATES]])
            if any(r[demo.FIX_KEY_BACKEND] == backend and r[demo.FIX_KEY_MODEL] == m
                   for r in _demo_runs.values())]
        if _models:
            _first = demo.DEMO_FW_MODEL if demo.DEMO_FW_MODEL in _models else _models[0]
            picker = {**picker, PICK_KEY_DEFAULT: _first, PICK_KEY_ALTERNATES: tuple(_models)}
    if picker is not None:
        warning = model_input_warning(backend)
        if warning:
            st.warning(warning)
        model_choices[backend] = model_input(
            picker[PICK_KEY_LABEL],
            picker[PICK_KEY_DEFAULT],
            alternates=picker[PICK_KEY_ALTERNATES],
            help=picker[PICK_KEY_HELP],
        )

with col_spk:
    SPEAKERS_EXACT = "Exact number"
    SPEAKERS_RANGE = "Range"
    SPEAKERS_AUTO  = "Auto-detect"
    speaker_mode = st.radio(
        "Speaker count",
        [SPEAKERS_EXACT, SPEAKERS_RANGE, SPEAKERS_AUTO],
        horizontal=True,
    )
    num_speakers  = None
    min_speakers  = None
    max_speakers  = None

    if speaker_mode == SPEAKERS_EXACT:
        num_speakers = st.number_input(
            "Number of speakers", min_value=1, max_value=50, value=10,
            help="Exact count dramatically improves diarization accuracy.",
        )
    elif speaker_mode == SPEAKERS_RANGE:
        r1, r2 = st.columns(2)
        min_speakers = r1.number_input("Min", min_value=1, max_value=50, value=5)
        max_speakers = r2.number_input("Max", min_value=1, max_value=50, value=15)

with col_lang:
    language = whisper_language_input(
        st, label="Language code (optional)",
    )

col_diar, col_fmt = st.columns(2)

with col_diar:
    no_diarize = st.checkbox(
        "Skip diarization (ASR only, no speaker labels)",
        value=False,
    )
    if demo.demo_mode():
        st.caption("In the demo, diarized runs were made with pyannote "
                   "(speaker-diarization-community-1); the settings below are not replayed.")
    
    diar_backend = labeled_selectbox(
        "Diarization method",
        list(DIAR_MODEL_DEFAULTS),
        label_fn=lambda x: _DIAR_LABELS.get(x, x),
    )
    
    default_model = default_diar_model(diar_backend)
        
    diar_model = model_input(
        "Diarization Model ID",
        default_model,
        help="Model ID from HuggingFace.",
    )
    
    hf_token = "" if demo.demo_mode() else hf_token_input(
        "hf_token_transcribe",
        help=f"Required for {DIAR_BACKEND_WHISPERX}/{DIAR_BACKEND_PYANNOTE} diarization. "
             "Get a free token at huggingface.co/settings/tokens. "
             "Accept model license first.",
    )

    if not no_diarize and not hf_token and not demo.demo_mode():
        st.warning(
            "No HuggingFace token set and 'Skip diarization' unticked — this run will "
            "silently produce no speaker labels (its output name gets 'no-diarization'). "
            "Add a token above or tick 'Skip diarization' before spending the multi-minute run."
        )

    with st.expander("Advanced Diarization Tuning"):
        st.markdown(
            "Fine-tune segmentation and clustering. "
            "Tune these values for your own recordings."
        )
        vad_min_dur_on = st.number_input(
            "Min Duration On (s)",
            min_value=0.0, max_value=2.0, value=_SPEC_DEFAULTS[TSPEC_KEY_VAD_MIN_DUR_ON], step=0.1,
            help="Minimum duration of a speech segment. Increase this to ignore very short blips of noise."
        )
        vad_min_dur_off = st.number_input(
            "Min Duration Off (s)",
            min_value=0.0, max_value=2.0, value=_SPEC_DEFAULTS[TSPEC_KEY_VAD_MIN_DUR_OFF], step=0.1,
            help="Minimum duration of silence between speech. Increase to merge gaps (around 1.0 often works well)."
        )
        _, clust_threshold = optional_slider(
            "Override clustering threshold", "Clustering threshold",
            0.1, 2.0, CLUST_THRESHOLD_DEFAULT, 0.1,
            help=f"Lower = fewer speakers, higher = more speakers. Default: ~{CLUST_THRESHOLD_DEFAULT}; around 0.5 often works well.",
        )
        _, min_cluster_size = optional_slider(
            "Override min cluster size", "Min cluster size",
            1, 50, MIN_CLUSTER_SIZE_DEFAULT, 1,
            help="Minimum embeddings per speaker cluster. Higher = fewer tiny fragments; around 20 often works well.",
        )

with col_fmt:
    output_formats = st.multiselect(
        "Output formats",
        OUTPUT_EXTENSIONS,
        default=[DEFAULT_OUTPUT_EXT],
        help="\n".join(
            f"{ext} = {_FMT_HELP.get(ext, FORMAT_INFO[ext.lstrip('.')][FMT_KEY_NAME])}"
            for ext in OUTPUT_EXTENSIONS
        ),
    )
    if not output_formats:
        output_formats = [DEFAULT_OUTPUT_EXT]

    st.divider()
    max_duration_val = st.number_input(
        "Max duration (seconds)",
        min_value=0.0, max_value=36000.0, value=0.0, step=30.0,
        help="Only transcribe the first N seconds of audio. Set to 0 for full file. Useful for testing settings on a short clip.",
    )
    max_duration = max_duration_val if max_duration_val > 0 else None

st.divider()


def _existing_transcripts(out_dir: Path, audio_stem: str) -> list[Path]:
    ts_len = len(datetime.datetime(2026, 1, 2, 3, 4, 5).strftime(TIMESTAMP_FMT))
    prefix = f"{audio_stem}_"
    found: list[Path] = []
    for ext in OUTPUT_EXTENSIONS:
        for p in out_dir.glob(f"{glob.escape(audio_stem)}_*{ext}"):
            try:
                datetime.datetime.strptime(p.name[len(prefix):][:ts_len], TIMESTAMP_FMT)
            except ValueError:
                continue
            found.append(p)
    return sorted(found)


def current_spec(audio_path: str, output_path: str | None = None,
                 estimate: bool = False) -> TranscribeSpec:
    backend_model = model_choices.get(backend)
    return TranscribeSpec(
        audio_path=audio_path,
        steps=chosen_preset_steps,
        params=params,
        backend=backend,
        backend_model=backend_model,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        language=language,
        output_path=output_path,
        hf_token=hf_token,
        no_diarize=no_diarize,
        estimate=estimate,
        diar_backend=diar_backend,
        diar_model=diar_model,
        vad_min_dur_on=vad_min_dur_on,
        vad_min_dur_off=vad_min_dur_off,
        clust_threshold=clust_threshold,
        min_cluster_size=min_cluster_size,
        max_duration=max_duration,
    )


tab_single, tab_batch = st.tabs(["📄 Single File", "📦 Batch"])


with tab_single:
    status, audio_path_val = audio_path_status()

    if status != PATH_OK:
        audio_file_picker(
            label=None,
            input_key="audio_path_tab",
            browse_key="browse_audio_tab",
        )
        if status == PATH_UNSET:
            st.info("Pick or type an audio/video path above — or use the sidebar picker.")
        else:
            st.error(FILE_NOT_FOUND_MSG.format(audio_path_val))
    else:
        file_loaded_success(audio_path_val)

        output_dir = Path(audio_path_val).parent
        if (st.session_state.pop(_REGEN_STEM_KEY, False)
                or st.session_state.get(_STEM_FOR_KEY) != audio_path_val):
            st.session_state[_STEM_FOR_KEY] = audio_path_val
            st.session_state[_STEM_WIDGET_KEY] = str(
                output_dir / current_spec(audio_path_val).output_stem())
        col_stem, col_regen = st.columns([5, 1])
        output_stem = col_stem.text_input(
            "Output base name (extensions added automatically)",
            key=_STEM_WIDGET_KEY,
        )
        if not demo_path_allowed(Path(output_stem).parent):
            st.error(DEMO_PATH_REFUSED)
            output_stem = str(output_dir / Path(output_stem).name)
        with col_regen:
            st.write("")
            if st.button("↻ New name", width="stretch", help="Regenerate the timestamped name from the current settings"):
                st.session_state[_REGEN_STEM_KEY] = True
                st.rerun()

        output_files = [f"{output_stem}{fmt}" for fmt in output_formats]
        st.caption(f"Will create: {', '.join(Path(f).name for f in output_files)}")

        st.divider()

        st.subheader("Generated command")

        cmd = current_spec(
            audio_path_val, output_path=f"{output_stem}{PRIMARY_OUTPUT_EXT}",
        ).to_display()

        st.code(cmd, language="bash")
        if len(output_formats) > 1 or PRIMARY_OUTPUT_EXT not in output_formats:
            st.caption(
                f"The CLI outputs JSON, which is then converted to: {', '.join(output_formats)}. "
                "You can copy this command and run it in a terminal, or click Run below."
            )
        else:
            st.caption("You can copy this and run it in a terminal, or click Run below.")

        st.divider()

        st.subheader("Run transcription")

        col_run, col_kill = st.columns([3, 1])
        with col_run:
            run_clicked = st.button("🚀  Run full transcription",
            type="primary", width="stretch", help="Streams live output. Expect 2–10 minutes depending on recording length and backend.",)
        with col_kill:
            estimate_clicked = st.button("⏱  Estimate Wait Time", width="stretch", help="Runs a 10-second test to predict how long the full transcription will take.",)

        json_output_path = f"{output_stem}{PRIMARY_OUTPUT_EXT}"

        def _run_spec(out_path: str, *, estimate: bool = False) -> tuple[str, dict]:
            spec = current_spec(audio_path_val, out_path, estimate=estimate)
            status: dict = {}
            log = VisibleLog(run_cli(spec.to_argv(), spec.child_env(), status=status))
            stream_cli(log, st.empty())
            return log.text, status

        _demo_run = None
        if demo.demo_mode():
            _demo_key = demo.transcribe_key(
                backend, model_choices.get(backend) if picker is not None else None,
                not no_diarize)
            _demo_run = _demo_runs.get(_demo_key) if demo.is_demo_audio(audio_path_val) else None
            if _demo_run is None:
                st.info("The demo server runs no model, so it replays runs made once for "
                        "the fictional meeting. "
                        + ("This combination has no stored run; pick another backend or model."
                           if demo.is_demo_audio(audio_path_val) else
                           "Your own recording can be transcribed in a local install "
                           "(see the README)."))
            else:
                st.caption(f"🎈 {demo.REPLAY_NOTE} Language, speaker count, preprocessing "
                           "and duration settings are not replayed: the run used the defaults.")

        if demo.demo_mode() and (estimate_clicked or run_clicked):
            if _demo_run is None:
                st.warning("Nothing to replay for these settings.")
            elif estimate_clicked:
                st.info(f"⏱ The stored run took {_demo_run[demo.FIX_KEY_ELAPSED]:.0f} s "
                        "on a GPU, models loading included.")
            else:
                st.code(_demo_run[demo.FIX_KEY_LOG], language="text")
                Path(json_output_path).write_text(
                    json.dumps(_demo_run[demo.FIX_KEY_SEGMENTS], ensure_ascii=False, indent=1),
                    encoding="utf-8")
                created_files = [str(p) for p in fan_out_warn(
                    json_output_path, output_stem, output_formats)]
                stash_result(_SINGLE_RUN_KEY, audio_path_val,
                             {_SINGLE_RUN_FILES: created_files})
            estimate_clicked = run_clicked = False

        if estimate_clicked:
            full_log, _ = _run_spec(json_output_path, estimate=True)
            est_line = estimate_from_log(full_log)
            if est_line:
                stash_result(_ESTIMATE_KEY, audio_path_val,
                             {_ESTIMATE_LINE: est_line})
            else:
                st.session_state.pop(_ESTIMATE_KEY, None)
                st.warning("The probe finished without an estimate — check the log above.")

        if run_clicked:
            st.session_state.pop(_ESTIMATE_KEY, None)
            full_log, run_status = _run_spec(json_output_path)

            if run_accepted(run_status, json_output_path):
                created_files = [
                    str(p) for p in fan_out_warn(
                        json_output_path, output_stem, output_formats)
                ]
                stash_result(_SINGLE_RUN_KEY, audio_path_val,
                             {_SINGLE_RUN_FILES: created_files})
            else:
                st.session_state.pop(_SINGLE_RUN_KEY, None)
                run_rc = run_status.get("returncode")
                if run_rc:
                    st.error(
                        f"Transcription failed (exit code {run_rc}). Any transcript "
                        "already at this path is from an earlier run and was not used. "
                        "Check the log above for errors."
                    )
                else:
                    st.warning(
                        "No output file found. Check the log above for errors. "
                        "Common issues: missing HuggingFace token, CUDA out of memory, "
                        "wrong file path."
                    )

        wait_estimate = stashed_result(_ESTIMATE_KEY, audio_path_val)
        if wait_estimate:
            st.info(f"⏱ {wait_estimate[_ESTIMATE_LINE]}")

        created_files = [f for f in (stashed_result(_SINGLE_RUN_KEY, audio_path_val) or {}).get(_SINGLE_RUN_FILES, [])
                         if Path(f).exists()]
        single_run_results(created_files,
                           stale=run_clicked and bool(st.session_state.get(_SINGLE_RUN_KEY)))

        st.divider()

        out_dir = Path(audio_path_val).parent
        existing = recent_files(
            out_dir, lambda f: f.suffix in set(OUTPUT_EXTENSIONS), 10)
        if existing:
            with st.expander(f"📄 Existing transcript files in {out_dir.name}/ ({len(existing)})"):
                for f in existing:
                    col_name, col_dl = st.columns([4, 1])
                    col_name.caption(f.name)
                    col_dl.download_button(
                        DL_ARROW,
                        data=f.read_text(encoding="utf-8"),
                        file_name=f.name,
                        mime=format_mime(f.suffix.lstrip(".")),
                        key=f"dl_{f.name}",
                    )


with tab_batch:
    st.markdown(
        "Add files with the browse button or paste absolute paths directly. "
        "All files will be transcribed sequentially using the settings above."
    )

    if picker_available():
        if st.button("📂 Browse for files…", key="batch_browse_files", width="content"):
            start = str(Path(st.session_state.get(AUDIO_PATH_KEY, "")).parent) \
                    if st.session_state.get(AUDIO_PATH_KEY) else ""
            picked = pick_files(start_dir=start, filter_type=FILTER_AUDIO)
            if picked:
                existing_raw = st.session_state.get(_BATCH_PATHS_KEY, "")
                existing_lines = [l.strip() for l in existing_raw.splitlines() if l.strip()]
                new_lines = [p for p in picked if p not in existing_lines]
                st.session_state[_BATCH_PATHS_KEY] = "\n".join(existing_lines + new_lines)
                st.rerun()

    batch_paths_raw = st.text_area(
        "Audio/video file paths (one per line)",
        height=150,
        placeholder="/recordings/meeting_01.wav\n/recordings/meeting_02.mp4\n/recordings/zoom_call.mkv\n...",
        key=_BATCH_PATHS_KEY,
    )

    batch_paths   = [p.strip() for p in batch_paths_raw.splitlines() if p.strip()]
    if demo.demo_mode():
        batch_paths = []
    valid_paths   = [p for p in batch_paths if Path(p).exists()]
    invalid_paths = [p for p in batch_paths if p not in valid_paths]

    if batch_paths:
        metric_row([
            {CELL_KEY_LABEL: "Valid files", CELL_KEY_VALUE: len(valid_paths)},
            {CELL_KEY_LABEL: "Not found", CELL_KEY_VALUE: len(invalid_paths)},
        ])
        if invalid_paths:
            with st.expander("Files not found"):
                for p in invalid_paths:
                    st.caption(f"❌ {p}")

    default_out_dir = str(Path(valid_paths[0]).parent) if valid_paths else ""
    batch_out_dir = dir_picker(
        state_key="batch_out_dir",
        input_key="batch_out_dir_input",
        browse_key="batch_browse_dir",
        input_label="Output directory",
        placeholder="/path/to/output/dir",
        help="All transcripts will be saved here. Defaults to the directory of the first file.",
        default=default_out_dir,
    )

    st.divider()

    st.caption(f"Output formats: {', '.join(output_formats)} ({len(output_formats) * len(valid_paths)} files will be created)")

    skip_existing = st.checkbox(
        "Skip files that already have a transcript",
        value=True,
        help="Before running, the output directory is scanned for transcripts this "
             "suite already wrote for each file (its name + '_' + a run timestamp); "
             "skips stay out of the progress bar. Untick to re-transcribe everything.",
    )

    if demo.demo_mode():
        st.info("Batch transcription runs in a local install: the demo server runs no model.")
    batch_run = st.button("🚀  Run Batch Transcription",
    type="primary",
    disabled=len(valid_paths) == 0 or demo.demo_mode(), width="stretch", )

    if batch_run:
        out_dir = Path(batch_out_dir) if batch_out_dir else Path(valid_paths[0]).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        skipped_outputs: dict[int, list[Path]] = {
            i: found for i, p in enumerate(valid_paths)
            if skip_existing and (found := _existing_transcripts(out_dir, Path(p).stem))
        }

        total = len(valid_paths) - len(skipped_outputs)
        with progress_run("Batch transcription") as prog:
            status_area = st.empty()
            log_expander = st.expander("Live log (last file)", expanded=True)
            log_box = log_expander.empty()

            results: list[dict] = [
                {ROW_FILE: p, ROW_OUTPUT: None, ROW_STATUS: STATUS_PENDING, ROW_ERROR: ""}
                for p in valid_paths
            ]
            for i, found in skipped_outputs.items():
                results[i][ROW_STATUS] = STATUS_SKIPPED
                results[i][ROW_ERROR] = f"already has transcript: {found[0].name}" + (
                    f" (+{len(found) - 1} more)" if len(found) > 1 else "")

            def render_status_table(results: list[dict]) -> str:
                icons = {STATUS_PENDING: "⏳", STATUS_RUNNING: "⚙️", STATUS_DONE: "✅",
                         STATUS_ERROR: "❌", STATUS_SKIPPED: "⏭"}
                lines = ["| # | File | Status |", "|---|------|--------|"]
                for i, r in enumerate(results, 1):
                    icon = icons.get(r[ROW_STATUS], "?")
                    fname = Path(r[ROW_FILE]).name
                    suffix = f" — {r[ROW_ERROR]}" if r[ROW_ERROR] else ""
                    lines.append(f"| {i} | `{fname}` | {icon} {r[ROW_STATUS]}{suffix} |")
                return "\n".join(lines)

            status_area.markdown(render_status_table(results))

            completed_outputs: list[Path] = []

            done = 0
            for i, audio_p in enumerate(valid_paths):
                if results[i][ROW_STATUS] == STATUS_SKIPPED:
                    continue
                results[i][ROW_STATUS] = STATUS_RUNNING
                status_area.markdown(render_status_table(results))

                out_stem = current_spec(audio_p).output_stem()
                json_path = str(out_dir / f"{out_stem}{PRIMARY_OUTPUT_EXT}")
                results[i][ROW_OUTPUT] = json_path

                spec = current_spec(audio_p, json_path)
                run_status: dict = {}
                log = VisibleLog(run_cli(spec.to_argv(), spec.child_env(), status=run_status))
                stream_cli(log, log_box, tail=40)
                full_log = log.text

                if run_accepted(run_status, json_path):
                    written = fan_out_warn(
                        json_path, out_dir / out_stem, output_formats,
                        ctx=Path(audio_p).name)
                    completed_outputs.extend(written)
                    written_names = {Path(p).name for p in written}
                    missing = [fmt for fmt in output_formats
                               if f"{out_stem}{fmt}" not in written_names]
                    if missing:
                        results[i][ROW_STATUS] = STATUS_ERROR
                        results[i][ROW_ERROR] = f"not written: {', '.join(missing)}"
                    else:
                        results[i][ROW_STATUS] = STATUS_DONE
                else:
                    results[i][ROW_STATUS] = STATUS_ERROR
                    last_lines = [l for l in full_log.splitlines() if l.strip()]
                    results[i][ROW_ERROR] = last_lines[-1][:60] if last_lines else "unknown error"

                done += 1
                prog.update(
                    done, total, text=f"{done} / {total} files processed",
                )
                status_area.markdown(render_status_table(results))

        n_done  = sum(1 for r in results if r[ROW_STATUS] == STATUS_DONE)
        n_error = sum(1 for r in results if r[ROW_STATUS] == STATUS_ERROR)
        n_skip  = sum(1 for r in results if r[ROW_STATUS] == STATUS_SKIPPED)
        if n_error == 0 and n_skip == 0:
            st.success(f"All {n_done} files transcribed successfully.")
        elif n_error == 0:
            st.success(f"{n_done} transcribed, {n_skip} skipped — transcripts already existed.")
        else:
            st.warning(f"{n_done} succeeded, {n_error} failed. Check the status table above.")

        if completed_outputs:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in completed_outputs:
                    zf.write(f, arcname=f.name)
            zip_buf.seek(0)

            now_str = datetime.datetime.now().strftime(TIMESTAMP_FMT)
            download_row([{
                DL_KEY_LABEL: f"ZIP — all {len(completed_outputs)} transcripts",
                DL_KEY_DATA: zip_buf,
                DL_KEY_FILE_NAME: f"transcripts_{now_str}.zip",
                DL_KEY_MIME: "application/zip",
                DL_KEY_TYPE: "primary",
            }])

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

import demo
from widgets import AUDIO_PATH_KEY

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = [REPO / "app.py", *sorted((REPO / "pages").glob("*.py"))]
TIMEOUT = 120


@pytest.fixture
def demo_on(monkeypatch, tmp_path):
    monkeypatch.setenv(demo.ENV_DEMO, "1")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("value, marker, expected", [
    ("1", False, True), ("true", False, True), ("YES", False, True), (" on ", False, True),
    ("0", True, False), ("false", True, False), ("No", True, False), ("off", True, False),
    (None, True, True), (None, False, False),
    ("", True, True), ("", False, False),
    ("maybe", True, True), ("maybe", False, False),
])
def test_demo_mode_env_and_marker_matrix(monkeypatch, tmp_path, value, marker, expected):
    monkeypatch.setattr(demo, "ROOT_DIR", tmp_path)
    if marker:
        (tmp_path / demo.MARKER_FILE).write_text("", encoding="utf-8")
    if value is None:
        monkeypatch.delenv(demo.ENV_DEMO, raising=False)
    else:
        monkeypatch.setenv(demo.ENV_DEMO, value)
    assert demo.demo_mode() is expected


def test_tests_run_with_demo_mode_off():
    assert demo.demo_mode() is False
    assert demo.off_page_reason("Polish") is None


def test_sample_files_are_committed_and_consistent():
    info = sf.info(str(demo.DEMO_AUDIO))
    assert (info.samplerate, info.channels) == (16000, 1)
    truth = json.loads(demo.DEMO_TRANSCRIPT.read_text(encoding="utf-8"))
    diarized = json.loads(demo.DEMO_DIARIZED.read_text(encoding="utf-8"))
    assert truth and len(diarized) > len(truth)
    assert all(0 <= s["start"] < s["end"] <= info.duration for s in truth + diarized)
    assert "Imaginary Bakery Guild" in truth[0]["text"]


@pytest.mark.skipif(shutil.which("flite") is None, reason="flite not installed")
def test_generator_reproduces_the_committed_files(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import make_demo_meeting as gen
    finally:
        sys.path.pop(0)
    pcm, truth, diarized = gen.build()
    out = tmp_path / "x.wav"
    sf.write(out, pcm, gen.SR, subtype="PCM_16", format="WAV")
    assert out.read_bytes() == demo.DEMO_AUDIO.read_bytes()
    for path, segs in ((demo.DEMO_TRANSCRIPT, truth), (demo.DEMO_DIARIZED, diarized)):
        assert path.read_text(encoding="utf-8") == json.dumps(
            segs, indent=2, ensure_ascii=False) + "\n"


def test_workspace_seeds_a_private_writable_copy(demo_on):
    ws = demo.workspace("abc/../def")
    assert ws["dir"].parent.parent == demo_on and ws["dir"].name == "abcdef"
    assert ws["audio"].read_bytes() == demo.DEMO_AUDIO.read_bytes()
    ws["transcript"].write_text("edited", encoding="utf-8")
    assert demo.workspace("abcdef")["transcript"].read_text(encoding="utf-8") == "edited"


@pytest.mark.parametrize("name, expected", [
    ("meeting.wav", "meeting.wav"), ("../../etc/passwd", "passwd"),
    ("a b?.mp3", "a_b_.mp3"), ("..", "upload"), (".wav", "wav"),
])
def test_safe_upload_name(name, expected):
    assert demo.safe_upload_name(name) == expected


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_page_renders_in_demo_mode(demo_on, script):
    at = AppTest.from_file(str(script), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    assert demo.BANNER_TEXT in [e.value for e in at.info]
    path = Path(at.session_state[AUDIO_PATH_KEY])
    assert path.name == demo.DEMO_AUDIO.name and path.is_relative_to(demo_on)


def test_the_page_the_server_cannot_run_shows_a_notice(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "10_Live_Transcription.py"),
                           default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("off in the demo" in w.value for w in at.warning)
    assert list(demo.OFF_PAGES) == ["Live Transcription"]


def _run(backend, model, diarized, text="Hello bakers."):
    return {demo.FIX_KEY_BACKEND: backend, demo.FIX_KEY_MODEL: model,
            demo.FIX_KEY_DIARIZED: diarized, demo.FIX_KEY_ELAPSED: 12.0,
            demo.FIX_KEY_LOG: f"stored log of {backend} {model}\n",
            demo.FIX_KEY_SEGMENTS: [{"start": 0.0, "end": 2.0, "text": text,
                                     **({"speaker": "SPEAKER_00"} if diarized else {})}]}


@pytest.fixture
def stored_runs(monkeypatch):
    runs = {demo.transcribe_key(*r[:3]): _run(*r) for r in [
        ("faster_whisper", "tiny", False), ("faster_whisper", "base", False),
        ("faster_whisper", "base", True), ("parakeet", None, True)]}
    monkeypatch.setattr(demo, "transcribe_runs", lambda: runs)
    return runs


def _no_model(*_a, **_k):
    raise AssertionError("the demo ran a model")


def test_transcribe_offers_every_backend_and_model_with_a_stored_run(demo_on, stored_runs):
    at = AppTest.from_file(str(REPO / "pages" / "3_Transcribe.py"), default_timeout=TIMEOUT).run()
    assert not at.exception
    backend = next(s for s in at.selectbox if s.label == "ASR backend")
    assert list(backend.options) == ["faster_whisper", "parakeet"]
    model = next(s for s in at.selectbox if s.label == "faster-whisper model")
    assert model.value == demo.DEMO_FW_MODEL
    assert list(model.options) == ["base", "tiny"]
    skip = next(c for c in at.checkbox if c.label.startswith("Skip diarization"))
    assert skip.value is False


def test_run_replays_the_stored_run_and_runs_no_model(demo_on, stored_runs, monkeypatch):
    import processing
    monkeypatch.setattr(processing, "run_cli", _no_model)
    at = AppTest.from_file(str(REPO / "pages" / "3_Transcribe.py"), default_timeout=TIMEOUT).run()
    next(b for b in at.button if "Run full transcription" in b.label).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(c.value.strip() == "stored log of faster_whisper base" for c in at.code)
    written = [p for p in demo_on.rglob("*") if p.is_file() and "backend-faster_whisper" in p.name]
    assert written, sorted(p.name for p in demo_on.rglob("*"))
    assert all("Hello bakers." in p.read_text() for p in written)


def test_own_recording_is_not_transcribed_in_the_demo(demo_on, stored_runs, monkeypatch):
    import processing
    monkeypatch.setattr(processing, "run_cli", _no_model)
    own = demo_on / "own.wav"
    sf.write(own, [0.0] * 16000, 16000)
    at = AppTest.from_file(str(REPO / "pages" / "3_Transcribe.py"), default_timeout=TIMEOUT)
    at.session_state[AUDIO_PATH_KEY] = str(own)
    at.run()
    assert any("local install" in i.value for i in at.info)
    next(b for b in at.button if "Run full transcription" in b.label).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Nothing to replay" in w.value for w in at.warning)


def test_no_scoring_model_runs_in_the_demo(demo_on):
    import numpy as np
    import transcription_scoring as ts
    for fn in (ts.score_by_transcription, ts.quick_transcribe):
        with pytest.raises(RuntimeError, match="runs no model"):
            fn(np.zeros(16000, np.float32), 16000)


def test_window_text_comes_from_the_stored_tiny_run(demo_on, stored_runs):
    assert demo.window_text(demo.DEMO_AUDIO, "tiny", 0.0, 5.0) == "Hello bakers."
    assert demo.window_text(demo.DEMO_AUDIO, "tiny", 3.0, 5.0) == ""
    assert demo.window_text(demo.DEMO_TRANSCRIPT, "tiny", 0.0, 5.0) is None


def test_cleanup_page_preselects_the_fictional_diarized_transcript(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "4_Diarization_Cleanup.py"),
                           default_timeout=TIMEOUT).run()
    assert not at.exception
    picked = Path(at.session_state["diar_path_input"])
    assert picked.is_relative_to(demo_on)
    assert picked.name.startswith(demo.DEMO_DIARIZED.stem)


def test_consistency_check_fits_the_one_minute_meeting(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "5_Consistency_Check.py"),
                           default_timeout=TIMEOUT).run()
    assert not at.exception
    assert not any("not enough room" in w.value for w in at.warning)
    assert any("Will process" in c.value for c in at.caption)


def test_demo_off_keeps_the_real_defaults():
    at = AppTest.from_file(str(REPO / "pages" / "3_Transcribe.py"), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert demo.BANNER_TEXT not in [e.value for e in at.info]
    model = next(s for s in at.selectbox if s.label == "faster-whisper model")
    assert model.value != demo.DEMO_FW_MODEL
    skip = next(c for c in at.checkbox if c.label.startswith("Skip diarization"))
    assert skip.value is False
    assert AUDIO_PATH_KEY not in at.session_state


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_sample_audio_is_not_git_ignored():
    rel = demo.DEMO_AUDIO.relative_to(REPO)
    res = subprocess.run(["git", "check-ignore", "-q", "--no-index", str(rel)], cwd=REPO)
    assert res.returncode == 1


def test_consistency_check_processes_clips_without_whisper_in_the_demo(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "5_Consistency_Check.py"),
                           default_timeout=TIMEOUT).run()
    next(b for b in at.button if b.label.startswith("▶ Process")).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.dataframe


def test_recent_transcript_button_picks_it(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "4_Diarization_Cleanup.py"),
                           default_timeout=TIMEOUT).run()
    btn = next(b for b in at.button if b.label == demo.DEMO_TRANSCRIPT.name)
    btn.click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert Path(at.session_state["diar_path_input"]).name == demo.DEMO_TRANSCRIPT.name


@pytest.mark.parametrize("script", SCRIPTS[1:], ids=lambda p: p.name)
def test_every_button_works_in_demo_mode(demo_on, script, monkeypatch):
    import processing
    monkeypatch.setattr(processing, "run_cli", _no_model)
    first = AppTest.from_file(str(script), default_timeout=TIMEOUT).run()
    labels = [b.label for b in first.button if not b.disabled]
    for label in labels:
        at = AppTest.from_file(str(script), default_timeout=TIMEOUT).run()
        next(b for b in at.button if b.label == label and not b.disabled).click()
        at.run()
        assert not at.exception, (label, [e.value for e in at.exception])


@pytest.mark.parametrize("script", SCRIPTS[1:], ids=lambda p: p.name)
def test_typed_paths_outside_the_session_folder_are_refused(demo_on, script):
    from widgets import DEMO_PATH_REFUSED
    outside = Path(__file__).resolve()
    at = AppTest.from_file(str(script), default_timeout=TIMEOUT).run()
    fields = [t for t in at.text_input if t.label == "Or type path manually"]
    for field in fields:
        field.set_value(str(outside))
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        assert any(e.value == DEMO_PATH_REFUSED for e in at.error), field.key
        assert at.session_state[AUDIO_PATH_KEY] != str(outside)
        state_key = field.key.removesuffix("_input")
        if state_key != field.key and state_key in at.session_state:
            assert at.session_state[state_key] != str(outside), state_key


def test_format_converter_batch_is_off_in_the_demo(demo_on):
    at = AppTest.from_file(str(REPO / "pages" / "6_Format_Converter.py"),
                           default_timeout=TIMEOUT).run()
    assert next(b for b in at.button if b.label == "🔄 Convert All Files").disabled


def test_transcribe_output_name_stays_in_the_session_folder(demo_on, stored_runs):
    at = AppTest.from_file(str(REPO / "pages" / "3_Transcribe.py"), default_timeout=TIMEOUT).run()
    stem = next(t for t in at.text_input if t.label.startswith("Output base name"))
    stem.set_value(str(demo_on.parent / "elsewhere" / "out"))
    at.run()
    next(b for b in at.button if "Run full transcription" in b.label).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not (demo_on.parent / "elsewhere").exists()
    assert any(p.name.startswith("out") for p in demo_on.rglob("*") if p.is_file())


def test_save_block_refuses_a_path_outside_the_session_folder(demo_on):
    from widgets import DEMO_PATH_REFUSED
    target = demo_on.parent / "elsewhere.txt"
    at = AppTest.from_file(str(REPO / "pages" / "4_Diarization_Cleanup.py"),
                           default_timeout=TIMEOUT).run()
    next(t for t in at.text_input if t.label == "Output path").set_value(str(target))
    at.run()
    next(b for b in at.button if b.label == "Save to disk").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(e.value == DEMO_PATH_REFUSED for e in at.error)
    assert not target.exists()

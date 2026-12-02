from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import format_converter
import processing
from format_converter import Segment, write_json

REPO = Path(__file__).resolve().parent.parent
PAGE = str(REPO / "pages" / "3_Transcribe.py")
RUN_SINGLE = "Run full transcription"
RUN_BATCH = "Run Batch Transcription"
STEM_KEY = "output_stem_single"
RESULT_KEY = "_single_run"
BATCH_PATHS_KEY = "batch_paths_text"

STALE_JSON = write_json([Segment(start=0.0, end=1.0,
                                 text="Words from an earlier run.",
                                 speaker="SPEAKER_00")])


def _stub_run_cli(monkeypatch, *, returncode: int, write_json_out: bool):
    calls = []

    def fake(cmd, env_extra=None, *, status=None):
        calls.append(cmd)
        out = cmd[cmd.index(processing.CLI_FLAG_OUTPUT) + 1]
        yield "loading model\n"
        if write_json_out:
            Path(out).write_text(STALE_JSON, encoding="utf-8")
        if returncode:
            yield "ValueError: unknown model id\n"
        if status is not None:
            status["returncode"] = returncode
        yield f"\nexit code {returncode}\n"

    monkeypatch.setattr(processing, "run_cli", fake)
    return calls


def _button(at, label):
    return next(b for b in at.button if label in b.label)


@pytest.fixture
def audio(tmp_path):
    wav = tmp_path / "meet.wav"
    wav.write_bytes(b"")
    return wav


def _page(audio):
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["audio_path"] = str(audio)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_single_failed_run_with_stale_output_is_not_shown_as_success(audio, monkeypatch):
    calls = _stub_run_cli(monkeypatch, returncode=1, write_json_out=False)
    at = _page(audio)
    stem = at.session_state[STEM_KEY]
    Path(f"{stem}.json").write_text(STALE_JSON, encoding="utf-8")

    _button(at, RUN_SINGLE).click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert calls, "the run button did not reach run_cli"
    assert not any("Created" in s.value for s in at.success)
    assert RESULT_KEY not in at.session_state
    assert any("exit code 1" in e.value for e in at.error)
    assert not Path(f"{stem}.txt").exists()


def test_single_successful_run_is_shown_as_success(audio, monkeypatch):
    _stub_run_cli(monkeypatch, returncode=0, write_json_out=True)
    at = _page(audio)
    stem = at.session_state[STEM_KEY]

    _button(at, RUN_SINGLE).click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert any("Created 1 file" in s.value for s in at.success)
    assert at.session_state[RESULT_KEY]["files"] == [f"{stem}.txt"]
    assert not at.error


def _batch(audio, formats):
    at = _page(audio)
    at.text_area(key=BATCH_PATHS_KEY).set_value(str(audio))
    at.multiselect[0].set_value(formats)
    at.run()
    at.checkbox[-1].uncheck()
    _button(at, RUN_BATCH).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _table(at) -> str:
    return "\n".join(m.value for m in at.markdown if "| # | File | Status |" in m.value)


def test_batch_row_with_failed_exit_is_not_done(audio, monkeypatch):
    _stub_run_cli(monkeypatch, returncode=1, write_json_out=True)
    at = _batch(audio, [".json"])

    assert "✅ done" not in _table(at)
    assert "❌ error" in _table(at)
    assert not any("transcribed successfully" in s.value for s in at.success)
    assert any("0 succeeded, 1 failed" in w.value for w in at.warning)


def test_batch_row_with_failed_format_is_not_done(audio, monkeypatch):
    _stub_run_cli(monkeypatch, returncode=0, write_json_out=True)
    real_convert = format_converter.convert_file

    def convert(src, dst, src_fmt, dst_fmt, *a, **kw):
        if dst_fmt == "srt":
            raise OSError("disk full")
        return real_convert(src, dst, src_fmt, dst_fmt, *a, **kw)

    monkeypatch.setattr(format_converter, "convert_file", convert)
    at = _batch(audio, [".json", ".srt"])

    table = _table(at)
    assert "✅ done" not in table
    assert "❌ error" in table and ".srt" in table
    assert any("conversion failed" in w.value for w in at.warning)
    assert not any("transcribed successfully" in s.value for s in at.success)
    assert any("0 succeeded, 1 failed" in w.value for w in at.warning)


def test_batch_row_with_every_output_is_done(audio, monkeypatch):
    _stub_run_cli(monkeypatch, returncode=0, write_json_out=True)
    at = _batch(audio, [".json", ".srt"])

    assert "✅ done" in _table(at)
    assert any("All 1 files transcribed successfully." in s.value for s in at.success)

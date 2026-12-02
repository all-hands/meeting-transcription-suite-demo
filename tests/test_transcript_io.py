from pathlib import Path

import pytest
import streamlit as st

from format_converter import (DIALOGUE_FORMAT, JSON_FORMAT, PLAIN_FORMAT,
                              SRT_FORMAT, Segment, TXT_FORMAT)

import transcript_io


class _Stop(Exception): ...


@pytest.fixture
def ui(monkeypatch):
    rec = type("UI", (), {})()
    rec.session_state = {}
    rec.info, rec.error, rec.success, rec.warning = [], [], [], []
    rec.markdown = []
    rec.save_clicked = False
    monkeypatch.setattr(st, "session_state", rec.session_state)
    monkeypatch.setattr(st, "info", rec.info.append)
    monkeypatch.setattr(st, "error", rec.error.append)
    monkeypatch.setattr(st, "success", rec.success.append)
    monkeypatch.setattr(st, "warning", rec.warning.append)
    monkeypatch.setattr(st, "markdown",
                        lambda text=None, **_: rec.markdown.append(text))

    def _stop():
        raise _Stop()

    monkeypatch.setattr(st, "stop", _stop)
    monkeypatch.setattr(st, "text_input",
                        lambda label, value="", key=None, **_: value)
    monkeypatch.setattr(st, "button", lambda *a, **_: rec.save_clicked)
    return rec


SEG_A = Segment(start=0.0, end=2.5, text="Hello there.", speaker="SPEAKER_00")
SEG_B = Segment(start=3.25, end=4.5, text="Second line.", speaker=None)


def _fields(segments):
    return [(s.start, s.end, s.text, s.speaker) for s in segments]


def test_save_then_load_roundtrips_per_format(tmp_path, ui):
    ui.save_clicked = True
    for fmt in (TXT_FORMAT, SRT_FORMAT, JSON_FORMAT):
        src = tmp_path / f"meet.{fmt}"
        out = transcript_io.save_transcript_block(
            src, [SEG_A, SEG_B], fmt, suffix="polished", key=f"out-{fmt}")
        assert out == str(tmp_path / f"meet_polished.{fmt}")
        assert ui.success[-1] == f"Saved to `{out}`"
        ui.session_state["pick"] = out
        got_src, segments, got_fmt = transcript_io.load_transcript_or_stop("pick")
        assert got_src == tmp_path / f"meet_polished.{fmt}"
        assert got_fmt == fmt
        assert _fields(segments) == [
            (0.0, 2.5, "Hello there.", "SPEAKER_00"),
            (3.25, 4.5, "Second line.", None),
        ]


def test_dialogue_loads_turns_then_resaves_timestamped_txt(tmp_path, ui):
    src = tmp_path / "meet.dialogue"
    src.write_text("ANNA: Good morning.\nBOB: Hi there.\n", encoding="utf-8")
    ui.session_state["pick"] = str(src)
    _, segments, fmt = transcript_io.load_transcript_or_stop("pick")
    assert fmt == DIALOGUE_FORMAT
    assert [(s.text, s.speaker) for s in segments] == [
        ("Good morning.", "ANNA"), ("Hi there.", "BOB")]
    assert [(s.start, s.end) for s in segments] == [(0.0, 1.0), (1.0, 2.0)]
    ui.save_clicked = True
    out = transcript_io.save_transcript_block(
        src, segments, fmt, suffix="clean", key="dlg-out")
    assert out == str(tmp_path / "meet_clean.txt")
    assert "[ANNA] Good morning." in Path(out).read_text(encoding="utf-8")


def test_engine_loader_keeps_its_lenient_fallback_for_unknown_extensions(tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("First line.\nSecond line goes here.\n\n", encoding="utf-8")
    segments, fmt = transcript_io._polish.load_transcript(src)
    assert fmt == DIALOGUE_FORMAT
    assert [s.text for s in segments] == ["First line.", "Second line goes here."]
    assert [s.speaker for s in segments] == [None, None]
    assert [(s.start, s.end) for s in segments] == [(0.0, 1.0), (1.0, 2.6)]

    empty = tmp_path / "blank.md"
    empty.write_text("\n", encoding="utf-8")
    assert transcript_io._polish.load_transcript(empty) == ([], PLAIN_FORMAT)


_TOKEN = "hf_DummyTokenNotReal0000"
_BENCH_LOG = (f"# CMD: python transcribe_meeting.py meeting.wav -o out.txt "
              f"--hf-token {_TOKEN} --no-diarize\n\nloading model\n")


@pytest.mark.parametrize("name", ["fw-large-v3.log", "benchmark.md",
                                  "benchmark.csv", "notes"])
def test_non_transcript_pick_is_warned_and_dropped(tmp_path, ui, name):
    src = tmp_path / name
    src.write_text(_BENCH_LOG, encoding="utf-8")
    ui.session_state["pick"] = str(src)
    calls = []
    with pytest.raises(_Stop):
        transcript_io.load_picked_file_or_stop("pick", calls.append)
    assert calls == []
    assert ui.warning == [
        f"`{name}` is not a transcript file, so it was not loaded. "
        "Pick a transcript in one of these formats: "
        ".txt, .json, .srt, .vtt, .dialogue, .dialog."]
    assert ui.session_state["pick"] == ""


def test_benchmark_log_never_becomes_transcript_segments(tmp_path, ui):
    src = tmp_path / "fw-large-v3.log"
    src.write_text(_BENCH_LOG, encoding="utf-8")
    ui.session_state["pick"] = str(src)
    with pytest.raises(_Stop):
        transcript_io.load_transcript_or_stop("pick")
    assert ui.success == []
    assert len(ui.warning) == 1 and _TOKEN not in ui.warning[0]


@pytest.mark.parametrize("name", ["ok.txt", "ok.json", "ok.srt", "ok.vtt",
                                  "ok.dialogue", "ok.dialog", "OK.TXT"])
def test_transcript_suffixes_still_reach_the_loader(tmp_path, ui, name):
    src = tmp_path / name
    src.write_text("hello", encoding="utf-8")
    ui.session_state["pick"] = str(src)
    assert transcript_io.load_picked_file_or_stop(
        "pick", lambda p: "loaded") == (src, "loaded")
    assert ui.warning == []
    assert ui.session_state["pick"] == str(src)


def test_plain_resave_writes_timestamped_txt(tmp_path, ui):
    ui.save_clicked = True
    src = tmp_path / "notes.md"
    out = transcript_io.save_transcript_block(
        src, [SEG_A], PLAIN_FORMAT, suffix="clean", key="plain-out")
    assert out == str(tmp_path / "notes_clean.txt")
    assert "[00:00:00.000 --> 00:00:02.500] [SPEAKER_00] Hello there." \
        in Path(out).read_text(encoding="utf-8")


def test_coerced_save_fmt_rules():
    assert transcript_io.coerced_save_fmt(TXT_FORMAT) == TXT_FORMAT
    assert transcript_io.coerced_save_fmt(DIALOGUE_FORMAT) == TXT_FORMAT
    assert transcript_io.coerced_save_fmt(PLAIN_FORMAT) == TXT_FORMAT
    assert transcript_io.coerced_save_fmt(SRT_FORMAT) == SRT_FORMAT
    assert transcript_io.coerced_save_fmt(JSON_FORMAT) == JSON_FORMAT


def test_save_transcript_block_reports_writer_failure(tmp_path, ui, monkeypatch):
    def boom(segments, path, fmt):
        raise ValueError("disk full")

    monkeypatch.setattr(transcript_io._polish, "save_transcript", boom)
    ui.save_clicked = True
    out = transcript_io.save_transcript_block(
        tmp_path / "meet.srt", [SEG_A], SRT_FORMAT, suffix="polished",
        key="fail-out", header="### Save")
    assert ui.markdown == ["### Save"]
    assert ui.error == ["Save failed: ValueError: disk full"]
    assert out == str(tmp_path / "meet_polished.srt")


def test_load_picked_file_or_stop_unset_path_stops(ui):
    ui.session_state["pick"] = ""
    calls = []
    with pytest.raises(_Stop):
        transcript_io.load_picked_file_or_stop("pick", calls.append)
    assert ui.info == ["Pick a transcript file in the sidebar to get started."]
    assert calls == []


def test_load_picked_file_or_stop_missing_on_disk_stops(tmp_path, ui):
    ui.session_state["pick"] = str(tmp_path / "ghost.srt")
    calls = []
    with pytest.raises(_Stop):
        transcript_io.load_picked_file_or_stop("pick", calls.append)
    assert ui.info == ["Pick a transcript file in the sidebar to get started."]
    assert calls == []


def test_load_picked_file_or_stop_noun_note_and_unset_content(tmp_path, ui):
    ui.session_state["pick"] = ""
    extras, calls = [], []
    with pytest.raises(_Stop):
        transcript_io.load_picked_file_or_stop(
            "pick", calls.append, noun="model",
            note="Auto-detect is on.", unset_content=lambda: extras.append(1))
    assert ui.info == [
        "Pick a model file in the sidebar to get started. Auto-detect is on."]
    assert extras == [1]
    assert calls == []


def test_load_picked_file_or_stop_loader_failure(tmp_path, ui):
    src = tmp_path / "bad.srt"
    src.write_text("junk", encoding="utf-8")
    ui.session_state["pick"] = str(src)

    def boom(path):
        raise ValueError("nope")

    with pytest.raises(_Stop):
        transcript_io.load_picked_file_or_stop("pick", boom)
    assert ui.error == ["Failed to load transcript: ValueError: nope"]


def test_load_picked_file_or_stop_happy_path(tmp_path, ui):
    src = tmp_path / "ok.txt"
    src.write_text("hello", encoding="utf-8")
    ui.session_state["pick"] = str(src)
    assert transcript_io.load_picked_file_or_stop(
        "pick", lambda p: "loaded") == (src, "loaded")
    assert ui.info == []
    assert ui.error == []


def test_load_transcript_or_stop_empty_file_warns_and_stops(tmp_path, ui):
    src = tmp_path / "empty.txt"
    src.write_text("\n", encoding="utf-8")
    ui.session_state["pick"] = str(src)
    with pytest.raises(_Stop):
        transcript_io.load_transcript_or_stop("pick")
    assert ui.warning == [
        "Loaded `empty.txt` but it contains **0 segments**. "
        "The file may be empty or in an unrecognised format."]


def test_loaded_transcript_banner_counts_working_copy(tmp_path, ui):
    transcript_io.loaded_transcript_banner(
        tmp_path / "meet.srt", [SEG_A, SEG_B], SRT_FORMAT)
    assert ui.success == ["Loaded `meet.srt` (srt, **2 segments**, 4 words)"]


def test_loaded_meta_banner_clause_shapes(tmp_path, ui):
    transcript_io.loaded_meta_banner(tmp_path / "meet.json", {
        transcript_io.META_KEY_FORMAT: JSON_FORMAT,
        transcript_io.META_KEY_SEGMENTS: 2,
        transcript_io.META_KEY_SPEAKERS: 2,
        transcript_io.META_KEY_WORDS: 7,
    })
    assert ui.success[-1] == "Loaded `meet.json` (json, **2 segments**, 2 speakers, 7 words)"

    transcript_io.loaded_meta_banner(tmp_path / "one.json", {
        transcript_io.META_KEY_FORMAT: JSON_FORMAT,
        transcript_io.META_KEY_SEGMENTS: 1,
        transcript_io.META_KEY_SPEAKERS: 1,
        transcript_io.META_KEY_WORDS: 3,
    })
    assert ui.success[-1] == "Loaded `one.json` (json, **1 segments**, 3 words)"

    transcript_io.loaded_meta_banner(
        tmp_path / "notes.txt", {transcript_io.META_KEY_WORDS: 5})
    assert ui.success[-1] == "Loaded `notes.txt` (txt, 5 words)"

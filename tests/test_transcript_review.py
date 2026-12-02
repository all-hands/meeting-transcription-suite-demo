from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import transcript_review as tr
from format_converter import JSON_FORMAT, Segment, dumps

REPO = Path(__file__).resolve().parent.parent


def _segs():
    return [Segment(0.0, 1.0, "Hello there.", "SPEAKER_00"),
            Segment(1.0, 2.0, "uh we we start now", "SPEAKER_01"),
            Segment(2.0, 3.0, "the end", "SPEAKER_00")]


def test_review_file_round_trips_and_refuses_another_transcript(tmp_path):
    p = tr.review_path(tmp_path / "m.json")
    assert p.name == "m.review.json"
    assert tr.load_review(p, 3) == {}
    items = {1: {tr.ITEM_KEY_TEXT: "we start now", tr.ITEM_KEY_SPEAKER: "SPEAKER_02"}}
    tr.save_review(p, "m.json", 3, items)
    assert tr.load_review(p, 3) == items
    with pytest.raises(tr.ReviewMismatch):
        tr.load_review(p, 4)
    assert not list(tmp_path.glob("*.tmp"))


def test_apply_review_replaces_text_and_speaker_by_index():
    out = tr.apply_review(_segs(), {1: {tr.ITEM_KEY_TEXT: "we start now",
                                        tr.ITEM_KEY_SPEAKER: "SPEAKER_02"}})
    assert [s.text for s in out] == ["Hello there.", "we start now", "the end"]
    assert out[1].speaker == "SPEAKER_02" and out[1].start == 1.0


def test_error_rate_ignores_case_punctuation_and_fillers():
    segs = _segs()
    assert tr.review_error_rate(segs, {}) is None
    same = {0: {tr.ITEM_KEY_TEXT: "hello there"}}
    assert tr.review_error_rate(segs, same) == (0.0, 2, 1)
    rate, words, n = tr.review_error_rate(segs, {1: {tr.ITEM_KEY_TEXT: "We start now."}})
    assert (round(rate, 4), words, n) == (round(1 / 3, 4), 3, 1)


def test_next_unreviewed_wraps_and_ends():
    assert tr.next_unreviewed(3, {0: {}, 1: {}}, 0) == 2
    assert tr.next_unreviewed(3, {1: {}, 2: {}}, 1) == 0
    assert tr.next_unreviewed(2, {0: {}, 1: {}}, 0) is None


def test_clip_is_the_padded_stretch(tmp_path):
    sr = 8000
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros((sr * 10, 2), np.float32), sr)
    data, csr = sf.read(io.BytesIO(tr.clip_wav(wav, 2.0, 3.0, pad=0.5)))
    assert csr == sr and len(data) == 2 * sr
    data, _ = sf.read(io.BytesIO(tr.clip_wav(wav, 0.1, 9.9, pad=1.0)))
    assert len(data) == 10 * sr


def test_page_saves_a_correction_and_moves_on(tmp_path):
    from streamlit.testing.v1 import AppTest
    from widgets import AUDIO_PATH_KEY
    transcript = tmp_path / "m.json"
    transcript.write_text(dumps(_segs(), JSON_FORMAT), encoding="utf-8")
    wav = tmp_path / "m.wav"
    sf.write(wav, np.zeros(16000 * 4, np.float32), 16000)

    at = AppTest.from_file(str(REPO / "pages" / "11_Review_Transcript.py"), default_timeout=60)
    at.session_state["review_transcript_path"] = str(transcript)
    at.session_state[AUDIO_PATH_KEY] = str(wav)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.text_area(key="review_text_0").set_value("Hello their.")
    next(b for b in at.button if b.label == "✅ Save and next").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]

    saved = json.loads(tr.review_path(transcript).read_text())
    assert saved["items"] == {"0": {"text": "Hello their.", "speaker": "SPEAKER_00"}}
    assert at.session_state["review_index"] == 1
    assert at.metric[1].value == "50.0%"


def test_other_transcript_is_cut_by_midpoint_and_scored():
    base = _segs()
    other = [Segment(0.0, 0.9, "hello there"), Segment(0.9, 1.9, "we start now"),
             Segment(1.9, 3.0, "the end")]
    items = {0: {tr.ITEM_KEY_TEXT: "Hello there."}, 1: {tr.ITEM_KEY_TEXT: "We start now."}}
    assert tr.text_in_span(other, 1.0, 2.0) == "we start now"
    rate, words, n = tr.other_error_rate(base, items, other)
    assert (rate, words, n) == (0.0, 5, 2)


def test_page_scores_other_transcripts_once_a_segment_is_reviewed(tmp_path):
    from streamlit.testing.v1 import AppTest
    from widgets import AUDIO_PATH_KEY
    transcript = tmp_path / "m.json"
    transcript.write_text(dumps(_segs(), JSON_FORMAT), encoding="utf-8")
    other = tmp_path / "o.json"
    other.write_text(dumps([Segment(0.0, 1.0, "hello where")], JSON_FORMAT), encoding="utf-8")
    wav = tmp_path / "m.wav"
    sf.write(wav, np.zeros(16000 * 4, np.float32), 16000)

    at = AppTest.from_file(str(REPO / "pages" / "11_Review_Transcript.py"), default_timeout=60)
    at.session_state["review_transcript_path"] = str(transcript)
    at.session_state[AUDIO_PATH_KEY] = str(wav)
    at.session_state["review_others"] = str(other)
    at.run()
    assert any("No segments reviewed yet" in i.value for i in at.info)
    assert not at.dataframe
    next(b for b in at.button if b.label == "✅ Save and next").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    table = at.dataframe[0].value
    assert list(table["Word error rate"]) == ["0.0%", "50.0%"]


def test_demo_page_reads_only_the_session_folder(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import demo
    monkeypatch.setenv(demo.ENV_DEMO, "1")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    outside = tmp_path / "outside.json"
    outside.write_text(dumps([Segment(0.0, 1.0, "secret words")], JSON_FORMAT), encoding="utf-8")

    at = AppTest.from_file(str(REPO / "pages" / "11_Review_Transcript.py"), default_timeout=60)
    at.session_state["review_others"] = str(outside)
    at.session_state["review_compare_path"] = str(outside)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("is not a transcript file" in w.value for w in at.warning)
    next(b for b in at.button if b.label == "✅ Save and next").click()
    at.run()
    table = at.dataframe[0].value
    assert list(table["Word error rate"])[1] == "not a transcript file"

    at = AppTest.from_file(str(REPO / "pages" / "11_Review_Transcript.py"), default_timeout=60)
    at.session_state["review_transcript_path"] = str(outside)
    at.run()
    assert any("only transcripts in your session's folder" in e.value for e in at.error)

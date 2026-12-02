import json

import pytest

import format_converter as fc
from format_converter import Segment

SEGS = [
    Segment(0.0, 2.5, "Hello everyone", "Alice"),
    Segment(2.5, 61.25, "Thanks, glad to be here: really", "SPEAKER_01"),
    Segment(3725.5, 3730.0, "No speaker on this one", None),
]


@pytest.mark.parametrize("fmt", [fc.TXT_FORMAT, fc.JSON_FORMAT, fc.SRT_FORMAT,
                                 fc.VTT_FORMAT])
def test_timed_formats_round_trip(fmt):
    back = fc.loads(fc.dumps(SEGS, fmt), fmt)
    assert [(s.start, s.end, s.text, s.speaker) for s in back] == \
           [(s.start, s.end, s.text, s.speaker) for s in SEGS]


def test_dialogue_round_trip_keeps_mixed_case_speakers():
    segs = [Segment(0, 1, "Hi there", "Alice"),
            Segment(1, 2, "Hello: colon in the text survives", "bob"),
            Segment(2, 3, "Third", "SPEAKER_00")]
    text = fc.write_dialogue(segs)
    assert text.splitlines()[0] == "Alice: Hi there"
    back = fc.parse_dialogue(text)
    assert [(s.speaker, s.text) for s in back] == \
           [(s.speaker, s.text) for s in segs]


def test_dialogue_has_no_timestamps_so_they_are_estimated_contiguously():
    back = fc.parse_dialogue("A: one two\nB: three")
    assert back[0].start == 0.0
    assert back[1].start == back[0].end
    assert all(s.end - s.start >= 1.0 for s in back)


def test_writer_labels_unknown_speaker_in_dialogue():
    assert fc.write_dialogue([Segment(0, 1, "hey", None)]) == "UNKNOWN: hey"


def test_convert_srt_to_dialogue_and_json():
    srt = "1\n00:00:01,000 --> 00:00:02,500\n[Alice] Hello\n\n" \
          "2\n00:00:03,000 --> 00:00:04,000\n[Bob] Hi\n"
    assert fc.convert_format(srt, "srt", "dialogue") == "Alice: Hello\nBob: Hi"
    data = json.loads(fc.convert_format(srt, "srt", "json"))
    assert data[0] == {"start": 1.0, "end": 2.5, "speaker": "Alice", "text": "Hello"}


def test_convert_unparsable_input_raises_instead_of_empty_success():
    with pytest.raises(ValueError, match="No segments could be parsed"):
        fc.convert_format("just some prose, no cues", "srt", "txt")


def test_unknown_formats_are_rejected():
    with pytest.raises(ValueError):
        fc.loads("x", "docx")
    with pytest.raises(ValueError):
        fc.dumps(SEGS, "docx")


def test_timestamp_parsing_tolerates_every_shape():
    assert fc.timestamp_to_seconds("01:02:03.5") == 3723.5
    assert fc.timestamp_to_seconds("02:03,250") == 123.25
    assert fc.timestamp_to_seconds("7.5") == 7.5
    assert fc.timestamp_to_seconds("garbage") == 0.0
    assert fc.format_timestamp(3725.5) == "01:02:05.500"


def test_roster_and_word_count_helpers():
    assert fc.speaker_names(SEGS) == ["Alice", "SPEAKER_01"]
    assert fc.word_count([Segment(0, 1, "a b  c"), Segment(1, 2, "d")]) == 4


def test_convert_file_autodetects_formats_and_dialog_alias(tmp_path):
    src = tmp_path / "talk.txt"
    src.write_text(fc.write_txt(SEGS), encoding="utf-8")
    out = tmp_path / "talk.srt"
    fc.convert_file(src, out)
    assert len(fc.parse_srt(out.read_text(encoding="utf-8"))) == len(SEGS)
    assert fc.canonical_input_format("x.dialog") == fc.DIALOGUE_FORMAT
    assert fc.canonical_input_format("x.pdf") is None

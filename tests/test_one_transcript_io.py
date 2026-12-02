from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str((Path(__file__).resolve().parents[1]
                        / "engine").resolve()))

import format_converter as fc  # noqa: E402
import polish  # noqa: E402
import transcribe_meeting as tm  # noqa: E402
import transcript_formats as tf  # noqa: E402

SEGS = [
    tf.Segment(0.0, 2.5, "Hello everyone", "SPEAKER_00"),
    tf.Segment(2.5, 61.25, "Thanks, glad to be here", "SPEAKER_01"),
    tf.Segment(3725.5, 3730.0, "No speaker on this one", None),
]


def test_one_segment_class_across_both_repos():
    assert fc.Segment is tf.Segment
    assert polish.Segment is tf.Segment
    assert tm.Segment is tf.Segment


def test_the_three_writers_are_one_writer():
    for fmt, webapp_writer in (
        ("srt", fc.write_srt), ("vtt", fc.write_vtt),
        ("txt", fc.write_txt), ("json", fc.write_json),
        ("dialogue", fc.write_dialogue),
    ):
        canonical = getattr(tf, f"write_{fmt}")(SEGS)
        assert webapp_writer(SEGS) == canonical

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "out.srt"
        tm.output_srt(SEGS, str(p))
        assert p.read_text(encoding="utf-8") == tf.write_srt(SEGS)
        pv = Path(d) / "out.vtt"
        tm.output_vtt(SEGS, str(pv))
        assert pv.read_text(encoding="utf-8") == tf.write_vtt(SEGS)
        pt = Path(d) / "out.txt"
        tm.output_text(SEGS, str(pt))
        assert pt.read_text(encoding="utf-8") == tf.write_txt(SEGS)


def test_polish_loads_and_saves_vtt_now():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.vtt"
        polish.save_transcript(SEGS, p, "vtt")
        loaded, fmt = polish.load_transcript(p)
        assert fmt == "vtt"
        assert [(s.start, s.end, s.text, s.speaker) for s in loaded] == \
               [(s.start, s.end, s.text, s.speaker) for s in SEGS]


def test_polish_round_trips_the_codecs_formats():
    import tempfile

    for fmt in ("txt", "srt", "json", "vtt"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / f"t.{fmt}"
            polish.save_transcript(SEGS, p, fmt)
            loaded, back_fmt = polish.load_transcript(p)
            assert back_fmt == fmt
            assert [(s.start, s.end, s.text, s.speaker) for s in loaded] == \
                   [(s.start, s.end, s.text, s.speaker) for s in SEGS]


def _key(segs):
    return [(s.start, s.end, s.text, s.speaker) for s in segs]


def _load(tmp_path, name, content):
    p = tmp_path / name
    p.write_bytes(content if isinstance(content, bytes)
                  else content.encode("utf-8"))
    return tf.load_transcript(p)


def test_dialogue_line_without_a_colon_is_kept(tmp_path):
    segs, fmt = _load(tmp_path, "x.dialogue",
                      "SPEAKER_00: line one\ncontinuation without colon\n"
                      "SPEAKER_01: next\n")
    assert fmt == "dialogue"
    assert [(s.speaker, s.text) for s in segs] == [
        ("SPEAKER_00", "line one continuation without colon"),
        ("SPEAKER_01", "next")]
    assert segs[0].end == 2.0 and segs[1].start == 2.0

    lead, _ = _load(tmp_path, "y.dialogue", "no speaker yet\nA: hi\n")
    assert [(s.speaker, s.text) for s in lead] == [
        (None, "no speaker yet"), ("A", "hi")]


def test_srt_cues_split_on_whitespace_only_separator_lines():
    text = ("1\n00:00:01,000 --> 00:00:02,000\nHello\n \n"
            "2\n00:00:02,500 --> 00:00:03,000\nNo speaker\n")
    assert _key(tf.parse_srt(text)) == [
        (1.0, 2.0, "Hello", None), (2.5, 3.0, "No speaker", None)]
    tabbed = text.replace("\n \n", "\n\t\n")
    assert _key(tf.parse_srt(tabbed)) == _key(tf.parse_srt(text))


def test_srt_cue_with_a_timing_line_and_no_text_is_kept():
    text = ("1\n00:00:01,000 --> 00:00:02,000\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nB\n")
    assert _key(tf.parse_srt(text)) == [
        (1.0, 2.0, "", None), (3.0, 4.0, "B", None)]
    assert _key(tf.parse_srt("1\n00:00:01,000 --> 00:00:02,000")) == [
        (1.0, 2.0, "", None)]


def test_every_parser_reads_crlf_and_cr_like_lf():
    srt = ("1\n00:00:01,000 --> 00:00:02,000\n[SPEAKER_00] A\nsecond\n\n"
           "2\n00:00:03,000 --> 00:00:04,000\nB\n")
    vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n<v A>x\n\n"
           "00:00:03.000 --> 00:00:04.000\n<v B>y\n")
    txt = ("[00:00:01.000 --> 00:00:02.000] [A] x\nmore\n"
           "[00:00:03.000 --> 00:00:04.000] [B] y\n")
    dialogue = "A: x\ncontinued\nB: y\n"
    plain = "one\n\ntwo\n"
    for parse, doc in ((tf.parse_srt, srt), (tf.parse_vtt, vtt),
                       (tf.parse_txt, txt), (tf.parse_dialogue, dialogue),
                       (tf.parse_dialogue_strict, dialogue),
                       (tf.parse_plain, plain)):
        expected = _key(parse(doc))
        assert len(expected) >= 2, parse.__name__
        assert _key(parse(doc.replace("\n", "\r\n"))) == expected, parse.__name__
        assert _key(parse(doc.replace("\n", "\r"))) == expected, parse.__name__
    assert _key(fc.parse_srt(srt.replace("\n", "\r\n"))) == _key(
        tf.parse_srt(srt))


def test_a_utf8_bom_never_reaches_a_speaker_label_or_eats_a_line(tmp_path):
    bom = b"\xef\xbb\xbf"
    segs, _ = _load(tmp_path, "a.dialogue", bom + b"SPEAKER_00: hi\nSPEAKER_01: yo\n")
    assert [s.speaker for s in segs] == ["SPEAKER_00", "SPEAKER_01"]
    segs, _ = _load(tmp_path, "b.txt",
                    bom + b"[00:00:01.000 --> 00:00:02.000] [A] first\n")
    assert _key(segs) == [(1.0, 2.0, "first", "A")]
    segs, _ = _load(tmp_path, "c.json",
                    bom + b'[{"start": 1, "end": 2, "text": "t"}]')
    assert _key(segs) == [(1.0, 2.0, "t", None)]
    assert tf.parse_dialogue("﻿A: x")[0].speaker == "A"


def test_vtt_closing_voice_tags_and_inline_markup_are_stripped():
    text = ("WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\n<v Bob Smith>Hi</v>\n\n"
            "2\n00:00:02.500 --> 00:00:03.000\n"
            "<v A><b>bold</b> and <i>italic</i> <c.yellow>cls</c> "
            "<00:00:02.700>timed</v>\n")
    assert _key(tf.parse_vtt(text)) == [
        (1.0, 2.0, "Hi", "Bob Smith"),
        (2.5, 3.0, "bold and italic cls timed", "A")]


def test_vtt_cue_splits_at_each_voice_change():
    text = ("WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n"
            "<v A>one two</v>\n<v B>three four</v>\n")
    segs = tf.parse_vtt(text)
    assert [(s.speaker, s.text) for s in segs] == [
        ("A", "one two"), ("B", "three four")]
    assert segs[0].start == 0.0 and segs[1].end == 4.0
    assert segs[0].end == segs[1].start == 2.0
    segs = tf.parse_vtt("00:00:00.000 --> 00:00:03.000\n<v A>one<v B>two three")
    assert [(s.speaker, s.text) for s in segs] == [("A", "one"), ("B", "two three")]
    (only,) = tf.parse_vtt("00:00:01.100 --> 00:00:02.200\n<v A>solo</v>")
    assert (only.start, only.end) == (1.1, 2.2)


def test_json_null_text_is_empty_and_a_missing_time_is_an_error():
    (seg,) = tf.parse_json('[{"start": 1, "end": 2, "speaker": "A", "text": null}]')
    assert (seg.text, seg.speaker) == ("", "A")
    (seg,) = tf.parse_json('[{"start": 1, "end": 2}]')
    assert seg.text == ""
    with pytest.raises(ValueError, match=r"item 1.*'end'"):
        tf.parse_json('[{"start": 0, "end": 1}, {"start": 1, "text": "x"}]')
    with pytest.raises(ValueError, match=r"item 0.*'start'"):
        tf.parse_json('[{"end": 2, "text": "x"}]')
    with pytest.raises(ValueError, match=r"item 0.*not a number"):
        tf.parse_json('[{"start": "soon", "end": 2}]')
    with pytest.raises(ValueError, match="list"):
        tf.parse_json('{"segments": []}')
    with pytest.raises(ValueError):
        fc.parse_json('[{"start": 1, "text": "x"}]')


def test_write_srt_of_no_segments_is_empty():
    assert tf.write_srt([]) == ""
    assert tf.parse_srt(tf.write_srt([])) == []
    assert tf.write_srt(SEGS).endswith("\n")


def test_txt_lines_with_comma_milliseconds_parse():
    segs = tf.parse_txt("[00:00:01,500 --> 00:00:02,250] [B] x\n"
                        "[00:00:03.000 --> 00:00:04.000] [A] y\n")
    assert _key(segs) == [(1.5, 2.25, "x", "B"), (3.0, 4.0, "y", "A")]


def test_format_timestamp_rounds_to_whole_milliseconds_and_clamps_at_zero():
    assert tf.format_timestamp(59.9996) == "00:01:00.000"
    assert tf.format_timestamp(3599.9999) == "01:00:00.000"
    assert tf.format_timestamp(-1.5) == "00:00:00.000"
    assert tf.format_timestamp(0) == "00:00:00.000"
    assert tf.format_timestamp(3725.5) == "01:02:05.500"
    assert tf.format_timestamp(360001.0) == "100:00:01.000"
    for t in (0.0, 0.001, 59.999, 61.25, 3725.5):
        assert tf.timestamp_to_seconds(tf.format_timestamp(t)) == pytest.approx(t)

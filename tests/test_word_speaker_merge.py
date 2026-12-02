from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[1]
                        / "engine").resolve()))

from transcript_formats import (Segment,  # noqa: E402
                                merge_transcription_with_diarization)

TURNS = [
    {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
    {"start": 2.5, "end": 5.0, "speaker": "SPEAKER_01"},
]


def test_words_split_at_the_real_boundary():
    seg = Segment(
        start=0.0, end=5.0, text="we cut right here",
        words=[(0.1, 0.4, " we"), (0.5, 0.9, " cut"),
               (2.6, 3.0, " right"), (3.1, 3.4, " here")],
    )
    out = merge_transcription_with_diarization([seg], TURNS)
    assert [(s.speaker, s.text) for s in out] == [
        ("SPEAKER_00", "we cut"),
        ("SPEAKER_01", "right here"),
    ]
    assert out[0].start == 0.1 and out[0].end == 0.9
    assert out[1].start == 2.6 and out[1].end == 3.4


def test_gap_word_falls_to_the_nearest_turn():
    seg = Segment(
        start=0.0, end=5.0, text="held then mine",
        words=[(1.6, 1.95, " held"), (2.40, 2.45, " then"),
               (3.0, 3.3, " mine")],
    )
    out = merge_transcription_with_diarization([seg], TURNS)
    assert [(s.speaker, s.text) for s in out] == [
        ("SPEAKER_00", "held"),
        ("SPEAKER_01", "then mine"),
    ]


def test_no_words_keeps_the_proportional_fallback():
    seg = Segment(start=0.0, end=5.0, text="one two three four five six")
    out = merge_transcription_with_diarization([seg], TURNS)
    assert len(out) == 2
    assert {s.speaker for s in out} == {"SPEAKER_00", "SPEAKER_01"}
    assert " ".join(s.text for s in out) == "one two three four five six"
    assert [len(s.text.split()) for s in out] == [3, 3]


def test_single_speaker_segment_untouched_and_words_default_empty():
    seg = Segment(start=0.2, end=1.8, text="only one voice here")
    assert seg.words == []
    out = merge_transcription_with_diarization([seg], TURNS)
    assert len(out) == 1
    assert out[0].speaker == "SPEAKER_00"
    assert out[0].text == "only one voice here"
    assert out[0].start == 0.2 and out[0].end == 1.8


def _rows(segs):
    return [(s.start, s.end, s.text, s.speaker) for s in segs]


def test_languages_without_spaces_are_not_corrupted():
    seg = Segment(0, 4, "你好世界",
                  words=[(0, 1, "你"), (1, 2, "好"), (2, 3, "世"), (3, 4, "界")])
    turns = [{"start": 0, "end": 2, "speaker": "A"},
             {"start": 2, "end": 4, "speaker": "B"}]
    assert _rows(merge_transcription_with_diarization([seg], turns)) == [
        (0, 2, "你好", "A"), (2, 4, "世界", "B")]


def test_space_delimited_words_keep_their_spaces_and_punctuation():
    seg = Segment(0, 4, "Hello, world. It's 3.5%!", words=[
        (0.0, 0.5, " Hello,"), (0.6, 1.0, " world."),
        (2.1, 2.4, " It's"), (2.5, 2.9, " 3.5%!")])
    turns = [{"start": 0, "end": 2, "speaker": "A"},
             {"start": 2, "end": 4, "speaker": "B"}]
    assert [(s.text, s.speaker) for s in
            merge_transcription_with_diarization([seg], turns)] == [
        ("Hello, world.", "A"), ("It's 3.5%!", "B")]


def test_words_of_a_turn_with_an_empty_speaker_are_kept_as_unknown():
    for label in ("", None):
        seg = Segment(0, 4, "a b", words=[(0, 1, " a"), (3, 4, " b")])
        turns = [{"start": 0, "end": 2, "speaker": label},
                 {"start": 2, "end": 4, "speaker": "B"}]
        out = merge_transcription_with_diarization([seg], turns)
        assert [(s.text, s.speaker) for s in out] == [
            ("a", "UNKNOWN"), ("b", "B")], label


def test_a_same_speaker_turn_inside_the_previous_one_does_not_shrink_it():
    turns = [{"start": 0, "end": 10, "speaker": "A"},
             {"start": 0.5, "end": 3, "speaker": "A"},
             {"start": 4, "end": 6, "speaker": "B"}]
    seg = Segment(0, 10, "a b c", words=[(0, 1, " a"), (5, 6, " b"),
                                         (9, 10, " c")])
    out = merge_transcription_with_diarization([seg], turns)
    assert [(s.text, s.speaker) for s in out] == [("a b c", "A")]
    plain = merge_transcription_with_diarization(
        [Segment(0, 10, "a b c d e f g h i j")], turns)
    assert [(s.speaker, len(s.text.split())) for s in plain] == [
        ("A", 8), ("B", 2)]


TWO_TURNS = [{"start": 0, "end": 2, "speaker": "A"},
             {"start": 2, "end": 4, "speaker": "B"}]


def test_words_outside_the_segment_are_clamped_to_it():
    seg = Segment(1, 3, "x y", words=[(0.2, 0.8, " x"), (3.2, 3.9, " y")])
    out = merge_transcription_with_diarization(
        [seg], [{"start": 0, "end": 2, "speaker": "A"},
                {"start": 2, "end": 4, "speaker": "B"}])
    assert out and all(1 <= s.start <= s.end <= 3 for s in out)
    assert " ".join(s.text for s in out) == "x y"


def test_a_word_that_ends_before_it_starts_falls_back_to_the_proportional_split():
    seg = Segment(0, 4, "alpha beta gamma delta",
                  words=[(1.0, 0.5, " alpha"), (1.0, 1.5, " beta"),
                         (2.5, 3.0, " gamma"), (3.0, 3.5, " delta")])
    proportional = merge_transcription_with_diarization(
        [Segment(0, 4, seg.text)], TWO_TURNS)
    assert _rows(merge_transcription_with_diarization([seg], TWO_TURNS)) == \
        _rows(proportional)


def test_non_monotonic_words_fall_back_instead_of_reordering():
    seg = Segment(0, 4, "a b", words=[(3, 4, " b"), (0, 1, " a")])
    out = merge_transcription_with_diarization([seg], TWO_TURNS)
    assert [s.start for s in out] == sorted(s.start for s in out)
    assert _rows(out) == _rows(merge_transcription_with_diarization(
        [Segment(0, 4, "a b")], TWO_TURNS))


def test_words_covering_only_part_of_the_text_fall_back_instead_of_dropping_it():
    seg = Segment(0, 4, "alpha beta gamma delta",
                  words=[(0.1, 0.9, " alpha"), (3.1, 3.9, " delta")])
    out = merge_transcription_with_diarization([seg], TWO_TURNS)
    assert " ".join(s.text for s in out).split() == [
        "alpha", "beta", "gamma", "delta"]
    assert _rows(out) == _rows(merge_transcription_with_diarization(
        [Segment(0, 4, seg.text)], TWO_TURNS))

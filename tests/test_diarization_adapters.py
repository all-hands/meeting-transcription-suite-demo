from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str((Path(__file__).resolve().parents[1]
                        / "engine").resolve()))

import diarization_adapters as da  # noqa: E402
from transcript_formats import Segment  # noqa: E402


def _word(start, end, word, speaker=None):
    w = {"start": start, "end": end, "word": word}
    if speaker is not None:
        w["speaker"] = speaker
    return w


def test_words_to_segments_splits_speaker_runs_and_fixes_punctuation():
    segs = [{
        "start": 0.0, "end": 3.0, "text": "unused",
        "words": [
            _word(0.0, 0.4, "Hello", "A"),
            _word(0.5, 0.9, "there", "A"),
            _word(1.0, 1.2, ",", "A"),
            _word(1.5, 2.0, "yes", "B"),
            _word(2.1, 2.6, "indeed", "B"),
        ],
    }]
    out = da.words_to_segments(segs)
    assert [(s.speaker, s.text, s.start, s.end) for s in out] == [
        ("A", "Hello there,", 0.0, 1.2),
        ("B", "yes indeed", 1.5, 2.6),
    ]


def test_words_to_segments_keeps_a_segment_without_words_as_is():
    segs = [
        {"start": 1.0, "end": 2.0, "text": "no words", "speaker": "C"},
        {"start": 2.0, "end": 3.0, "text": "unlabelled"},
    ]
    out = da.words_to_segments(segs)
    assert out == [
        Segment(start=1.0, end=2.0, text="no words", speaker="C"),
        Segment(start=2.0, end=3.0, text="unlabelled", speaker="UNKNOWN"),
    ]


def test_assign_words_hands_aligned_words_to_whisperx_then_folds(monkeypatch):
    calls = {}

    def fake_assign(diarize_segments, aligned):
        calls["args"] = (diarize_segments, aligned)
        return {"segments": [{
            "start": 0.0, "end": 1.0, "text": "a b",
            "words": [_word(0.0, 0.5, "a", "X"), _word(0.5, 1.0, "b", "Y")],
        }]}

    fake = types.ModuleType("whisperx")
    fake.assign_word_speakers = fake_assign
    monkeypatch.setitem(sys.modules, "whisperx", fake)

    out = da._assign_words("DIARIZATION", "ALIGNED", "tag")

    assert calls["args"] == ("DIARIZATION", "ALIGNED")
    assert [(s.speaker, s.text) for s in out] == [("X", "a"), ("Y", "b")]


def test_adapter_table_has_the_two_backends():
    assert set(da.DIARIZATION_ADAPTERS) == {"whisperx", "pyannote"}
    assert da.DIARIZATION_ADAPTERS["pyannote"] is da.run_pyannote_diarization


def test_page_three_offers_exactly_the_cli_backends():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model_catalog import DIAR_MODEL_DEFAULTS
    assert list(DIAR_MODEL_DEFAULTS) == list(da.DIARIZATION_ADAPTERS)


def _fake_pyannote(monkeypatch):
    seen = []

    class Pipeline:
        @staticmethod
        def from_pretrained(name, **_kw):
            seen.append(name)
            return None

    pkg = types.ModuleType("pyannote")
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = Pipeline
    pkg.audio = audio
    monkeypatch.setitem(sys.modules, "pyannote", pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    return seen


def test_pyannote_model_passes_an_empty_string_through(monkeypatch):
    seen = _fake_pyannote(monkeypatch)
    with pytest.raises(RuntimeError):
        da.pyannote_turns("x.wav", da.DiarizationParams(hf_token="t", model=""))
    assert seen == [""]


def test_pyannote_model_defaults_only_when_not_given(monkeypatch):
    seen = _fake_pyannote(monkeypatch)
    with pytest.raises(RuntimeError):
        da.pyannote_turns("x.wav", da.DiarizationParams(hf_token="t"))
    assert seen == [da.PYANNOTE_DEFAULT_MODEL]


def test_diar_backend_choices_are_the_adapter_table_keys():
    import transcribe_meeting
    action = next(a for a in transcribe_meeting.build_parser()._actions
                  if "--diar-backend" in a.option_strings)
    assert list(action.choices) == list(da.DIARIZATION_ADAPTERS)


def test_model_catalog_diar_ids_match_the_adapter_registry():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import model_catalog as mc

    assert set(mc.DIAR_MODEL_DEFAULTS) == set(da.DIARIZATION_ADAPTERS)


def test_pyannote_turns_prefer_the_exclusive_diarization(monkeypatch):
    from pyannote.core import Annotation, Segment

    overlapping, exclusive = Annotation(), Annotation()
    overlapping[Segment(0, 2)] = "A"
    overlapping[Segment(1, 3)] = "B"
    exclusive[Segment(0, 1.5)] = "A"
    exclusive[Segment(1.5, 3)] = "B"

    class Out:
        speaker_diarization = overlapping
        exclusive_speaker_diarization = exclusive

    class Pipe:
        def to(self, _device):
            return self

        def __call__(self, _path, **_kw):
            return Out()

    class Pipeline:
        @staticmethod
        def from_pretrained(_name, **_kw):
            return Pipe()

    import pyannote.audio
    monkeypatch.setattr(pyannote.audio, "Pipeline", Pipeline)
    turns = da.pyannote_turns("x.wav", da.DiarizationParams(hf_token="t"))
    assert [(t["start"], t["end"], t["speaker"]) for t in turns] == [
        (0.0, 1.5, "A"), (1.5, 3.0, "B")]

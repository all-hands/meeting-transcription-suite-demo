import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

import live_asr
from live_asr import LiveSegment, run_post_hoc_diarization


@dataclass
class _Turn:
    start: float
    end: float


class _Annotation:
    def __init__(self, turns):
        self._turns = turns

    def itertracks(self, yield_label=False):
        for i, (s, e, spk) in enumerate(self._turns):
            yield _Turn(s, e), f"t{i}", spk


@dataclass
class _DiarizeOutput:
    speaker_diarization: _Annotation
    exclusive_speaker_diarization: _Annotation


def _fake_pyannote(monkeypatch, result, calls):
    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, revision=None, hparams_file=None,
                            subfolder=None, token=None, cache_dir=None):
            calls.append(("from_pretrained", checkpoint, token))
            return cls()

        def to(self, device):
            return self

        def __call__(self, file, **kwargs):
            calls.append(("call", file["sample_rate"], kwargs))
            return result

    mod = types.ModuleType("pyannote.audio")
    mod.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", mod)
    monkeypatch.setattr(live_asr, "PYANNOTE_OK", True)


def _segments():
    return [
        LiveSegment(text="hello there", start=0.0, end=2.0, speaker=None),
        LiveSegment(text="hi back", start=2.5, end=4.5, speaker=None),
        LiveSegment(text="and again", start=4.6, end=6.0, speaker=None),
    ]


@pytest.mark.parametrize("wrap", [True, False], ids=["DiarizeOutput", "Annotation"])
def test_speakers_assigned_by_largest_overlap(monkeypatch, wrap):
    ann = _Annotation([(0.0, 2.2, "SPK_A"), (2.2, 4.8, "SPK_B"), (4.8, 6.0, "SPK_A")])
    result = _DiarizeOutput(ann, ann) if wrap else ann
    calls = []
    _fake_pyannote(monkeypatch, result, calls)
    audio = np.zeros(6 * 16000, dtype=np.float32)
    out = run_post_hoc_diarization(audio, 16000, _segments(), "hf_x", num_speakers=2)
    assert [s.speaker for s in out] == ["SPK_A", "SPK_B", "SPK_A"]
    assert [(s.text, s.start, s.end) for s in out] == [
        (s.text, s.start, s.end) for s in _segments()]
    assert calls[0][0] == "from_pretrained" and calls[0][2] == "hf_x"
    assert calls[1] == ("call", 16000, {"num_speakers": 2})


def test_empty_token_passes_none(monkeypatch):
    calls = []
    _fake_pyannote(monkeypatch, _DiarizeOutput(_Annotation([]), _Annotation([])), calls)
    out = run_post_hoc_diarization(np.zeros(16000, dtype=np.float32), 16000,
                                   _segments()[:1], "")
    assert calls[0][2] is None
    assert out[0].speaker is None

import sys
import types

import numpy as np
import pytest
import torch

import live_backends as lb
from live_asr import LiveTranscriber

SR = LiveTranscriber.TARGET_SAMPLE_RATE

TOKENS = [{"token": "Hel", "start": 0.08, "end": 0.24},
          {"token": "lo", "start": 0.24, "end": 0.40},
          {"token": " world", "start": 0.56, "end": 0.88},
          {"token": ",", "start": 0.88, "end": 0.88},
          {"token": " again", "start": 1.20, "end": 1.52},
          {"token": ".", "start": 1.52, "end": 1.52}]


class _Inputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, audio, sampling_rate, return_tensors):
        self.calls.append((len(audio), sampling_rate, return_tensors))
        return _Inputs(input_features=torch.zeros(1, 4, 128))

    def decode(self, seq, durations):
        assert seq.shape[0] == 1 and durations.shape[0] == 1
        return "Hello world, again.", [list(TOKENS)]


class FakeModel:
    def __init__(self, dtype=torch.float32):
        self.dtype = dtype
        self.generate_kwargs = None

    def generate(self, **kw):
        self.generate_kwargs = kw
        return types.SimpleNamespace(sequences=torch.zeros(1, 6, dtype=torch.long),
                                     durations=torch.ones(1, 6, dtype=torch.long))


def _ctx(model=None, processor=None):
    ctx = LiveTranscriber(backend=lb.LIVE_BACKEND_PARAKEET, model_name=lb.PARAKEET_MODEL)
    ctx.asr_model = model or FakeModel()
    ctx.asr_processor = processor or FakeProcessor()
    return ctx


def test_tokens_join_into_words_with_their_punctuation():
    assert lb._tokens_to_live_words(TOKENS) == [
        (0.08, 0.40, "Hello"), (0.56, 0.88, "world,"), (1.20, 1.52, "again.")]


def test_blank_tokens_make_no_word():
    assert lb._tokens_to_live_words([{"token": " ", "start": 0.0, "end": 0.1}]) == []
    assert lb._tokens_to_live_words([]) == []


def test_transcribe_words_returns_chunk_relative_times():
    proc, model = FakeProcessor(), FakeModel(dtype=torch.bfloat16)
    ctx = _ctx(model, proc)
    words = lb.adapter_for(lb.LIVE_BACKEND_PARAKEET).transcribe_words(
        ctx, np.zeros(SR * 2, np.float32))
    assert [w for _, _, w in words] == ["Hello", "world,", "again."]
    assert words[0][0] == pytest.approx(0.08)
    assert proc.calls == [(SR * 2, SR, "pt")]
    assert model.generate_kwargs["input_features"].dtype == torch.bfloat16
    assert model.generate_kwargs["return_dict_in_generate"] is True


def test_transcribe_joins_the_words_and_empty_audio_is_silent():
    adapter = lb.adapter_for(lb.LIVE_BACKEND_PARAKEET)
    assert adapter.transcribe(_ctx(), np.zeros(SR, np.float32)) == "Hello world, again."
    proc = FakeProcessor()
    assert adapter.transcribe_words(_ctx(processor=proc), np.zeros(0, np.float32)) == []
    assert proc.calls == []


@pytest.mark.parametrize("cuda, dtype, device",
                         [(False, torch.float32, "cpu"), (True, torch.bfloat16, "cuda")])
def test_load_picks_dtype_and_device(monkeypatch, cuda, dtype, device):
    seen = {}

    class FakeTDT:
        @classmethod
        def from_pretrained(cls, name, dtype):
            seen["name"], seen["dtype"] = name, dtype
            return cls()

        def to(self, dev):
            seen["device"] = dev
            return self

        def eval(self):
            return self

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(name):
            return FakeProcessor()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor, fake_tf.ParakeetForTDT = FakeAutoProcessor, FakeTDT
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    ctx = LiveTranscriber(backend=lb.LIVE_BACKEND_PARAKEET, model_name=lb.PARAKEET_MODEL)
    ctx._load_asr_model()
    assert seen == {"name": lb.PARAKEET_MODEL, "dtype": dtype, "device": device}
    assert ctx.asr_device == device
    assert isinstance(ctx.asr_processor, FakeProcessor)


def test_parakeet_is_listed_once_even_with_nemo(monkeypatch):
    monkeypatch.setattr(lb._NeMoBackend, "available", True)
    monkeypatch.setattr(lb._ParakeetBackend, "available", True)
    rows = [e for e in lb.build_model_catalog() if e[lb.CATALOG_MODEL] == lb.PARAKEET_MODEL]
    assert [e[lb.CATALOG_BACKEND] for e in rows] == [lb.LIVE_BACKEND_PARAKEET]


def test_probe_needs_transformers_parakeet_and_librosa(monkeypatch):
    found = {"transformers.models.parakeet": True, "librosa": False}
    monkeypatch.setattr(lb, "_imports_ok", lambda m: found[m])
    assert lb.check_parakeet() is False
    found["librosa"] = True
    assert lb.check_parakeet() is True


def test_page_10_renders_with_parakeet_picked(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from live_page_fakes import fake_audio_input

    monkeypatch.setattr(lb._ParakeetBackend, "available", True)
    fake_audio_input(monkeypatch)
    page = Path(__file__).resolve().parent.parent / "pages" / "10_Live_Transcription.py"
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    model = at.selectbox(key="model_choice")
    label = next(o for o in model.options if o.startswith(f"{lb.LIVE_BACKEND_PARAKEET} "))
    model.select(label).run()
    assert not at.exception, [e.value for e in at.exception]
    chunk = next(s for s in at.slider if s.label == "Chunk duration (seconds)")
    assert f"With {lb.LIVE_BACKEND_PARAKEET}, each pass also re-hears" in chunk.help
    assert any("Parakeet downloads" in c.value for c in at.caption)

import sys
import types

import numpy as np
import pytest

import transcription_scoring as ts
from model_catalog import FW_BEAM_SIZE, FW_CPU_COMPUTE_TYPE

SR = 16_000


class _FakeWhisperModel:
    built: list[tuple] = []
    calls: list[dict] = []

    def __init__(self, model_name, device, compute_type):
        self.built.append((model_name, device, compute_type))

    def transcribe(self, audio, beam_size, language, vad_filter):
        self.calls.append(
            {"beam_size": beam_size, "language": language, "vad_filter": vad_filter}
        )
        seg = types.SimpleNamespace(
            text=" hello world ", avg_logprob=-0.2, no_speech_prob=0.1
        )
        return iter([seg]), types.SimpleNamespace()


@pytest.fixture(autouse=True)
def _fake_fw_pkg(monkeypatch):
    ts.release_fw_models()
    _FakeWhisperModel.built.clear()
    _FakeWhisperModel.calls.clear()
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=_FakeWhisperModel))
    yield
    ts.release_fw_models()


def test_fw_transcribe_builds_the_model_once_and_passes_the_preset():
    audio = np.zeros(SR, dtype=np.float32)
    for _ in range(2):
        stats, text = ts._fw_transcribe(audio, "tiny", "en")
    assert len(_FakeWhisperModel.built) == 1
    assert _FakeWhisperModel.built[0] == ("tiny", "cpu", FW_CPU_COMPUTE_TYPE)
    assert _FakeWhisperModel.calls[-1] == {
        "beam_size": FW_BEAM_SIZE, "language": "en", "vad_filter": False,
    }
    assert stats == [(-0.2, 0.1)]
    assert text == "hello world"


def test_distinct_model_names_each_build_their_own_model():
    audio = np.zeros(SR, dtype=np.float32)
    ts._fw_transcribe(audio, "tiny", None)
    ts._fw_transcribe(audio, "base", None)
    assert [name for name, _dev, _ct in _FakeWhisperModel.built] == ["tiny", "base"]


def test_release_fw_models_drops_the_cache_and_forces_a_rebuild():
    audio = np.zeros(SR, dtype=np.float32)
    ts._fw_transcribe(audio, "tiny", None)
    assert len(_FakeWhisperModel.built) == 1
    ts.release_fw_models()
    assert not ts._fw_models
    ts._fw_transcribe(audio, "tiny", None)
    assert len(_FakeWhisperModel.built) == 2


class _FakeOwModel:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def transcribe(self, path, **opts):
        import os
        assert os.path.exists(path)
        if self.fail:
            raise RuntimeError("transcribe exploded")
        return {"text": " hi ", "segments": [
            {"avg_logprob": -0.1, "no_speech_prob": 0.0}]}


def _ow_env(monkeypatch, tmp_path, model):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    monkeypatch.setitem(sys.modules, "whisper", types.SimpleNamespace(
        load_model=lambda name: model))


def test_ow_transcribe_removes_its_temp_wav_on_success(monkeypatch, tmp_path):
    _ow_env(monkeypatch, tmp_path, _FakeOwModel())
    audio = np.zeros(SR, dtype=np.float32)
    stats, text = ts._ow_transcribe(audio, SR, "tiny", None)
    assert text == "hi" and stats == [(-0.1, 0.0)]
    assert list(tmp_path.iterdir()) == []


def test_ow_transcribe_removes_its_temp_wav_when_transcribe_raises(monkeypatch, tmp_path):
    _ow_env(monkeypatch, tmp_path, _FakeOwModel(fail=True))
    with pytest.raises(RuntimeError, match="exploded"):
        ts._ow_transcribe(np.zeros(SR, dtype=np.float32), SR, "tiny", None)
    assert list(tmp_path.iterdir()) == []


def test_ow_transcribe_removes_its_temp_wav_when_the_write_raises(monkeypatch, tmp_path):
    _ow_env(monkeypatch, tmp_path, _FakeOwModel())

    def boom(*_a, **_k):
        raise OSError("No space left on device")
    monkeypatch.setattr(ts.sf, "write", boom)
    with pytest.raises(OSError):
        ts._ow_transcribe(np.zeros(SR, dtype=np.float32), SR, "tiny", None)
    assert list(tmp_path.iterdir()) == []


def test_concurrent_cold_calls_build_the_model_once(monkeypatch):
    import threading
    import time

    class SlowModel(_FakeWhisperModel):
        def __init__(self, *a, **k):
            time.sleep(0.2)
            super().__init__(*a, **k)

    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=SlowModel))
    audio = np.zeros(SR, dtype=np.float32)
    start = threading.Barrier(4)
    results: list = []

    def work():
        start.wait()
        results.append(ts._fw_transcribe(audio, "tiny", "en"))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert len(_FakeWhisperModel.built) == 1


def test_a_different_model_name_evicts_the_cached_one():
    audio = np.zeros(SR, dtype=np.float32)
    ts._fw_transcribe(audio, "tiny", None)
    ts._fw_transcribe(audio, "base", None)
    assert list(ts._fw_models) == ["base"]
    ts._fw_transcribe(audio, "tiny", None)
    assert [n for n, _d, _c in _FakeWhisperModel.built] == ["tiny", "base", "tiny"]
    assert list(ts._fw_models) == ["tiny"]

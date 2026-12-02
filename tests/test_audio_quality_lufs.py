import importlib.util

import numpy as np
import pytest

import audio_quality as aq

SR = 16_000


def _sine_plus_silence() -> np.ndarray:
    t = np.arange(int(SR * 3.0)) / SR
    sine = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.concatenate([sine, np.zeros(SR, dtype=np.float32)])


def _forced_absent(monkeypatch) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name: None if name == "pyloudnorm" else real_find_spec(name),
    )


def test_compute_metrics_reports_integrated_lufs_for_sine_plus_silence():
    pytest.importorskip("pyloudnorm")
    m = aq.compute_metrics(_sine_plus_silence(), SR, with_lufs=True)
    lufs = m[aq.METRIC_LUFS]
    assert lufs is not None
    assert -18.0 < lufs < -11.0


def test_analyze_audio_surfaces_the_same_lufs():
    pytest.importorskip("pyloudnorm")
    a = aq.analyze_audio(_sine_plus_silence(), SR)
    assert -18.0 < a[aq.METRIC_LUFS] < -11.0
    m = aq.compute_metrics(_sine_plus_silence(), SR, with_lufs=True)
    assert a[aq.METRIC_LUFS] == m[aq.METRIC_LUFS]


def test_lufs_is_none_when_pyloudnorm_is_absent(monkeypatch):
    _forced_absent(monkeypatch)
    m = aq.compute_metrics(_sine_plus_silence(), SR, with_lufs=True)
    a = aq.analyze_audio(_sine_plus_silence(), SR)
    assert m[aq.METRIC_LUFS] is None
    assert a[aq.METRIC_LUFS] is None


def test_absent_dependency_leaves_every_other_metric_untouched(monkeypatch):
    audio = _sine_plus_silence()
    m = aq.compute_metrics(audio, SR, with_lufs=True)
    a = aq.analyze_audio(audio, SR)
    _forced_absent(monkeypatch)
    m_absent = aq.compute_metrics(audio, SR, with_lufs=True)
    a_absent = aq.analyze_audio(audio, SR)
    m[aq.METRIC_LUFS] = a[aq.METRIC_LUFS] = None
    assert m_absent == m
    assert a_absent == a


def test_lufs_is_none_below_the_gating_block_floor():
    m = aq.compute_metrics(np.zeros(100, dtype=np.float32), SR, with_lufs=True)
    assert m[aq.METRIC_LUFS] is None
    assert m[aq.METRIC_NEAR_SILENCE] is True


@pytest.mark.parametrize("name,audio", [
    ("digital silence", np.zeros(SR * 2, dtype=np.float32)),
    ("sub-threshold noise", np.full(SR * 2, 1e-6, dtype=np.float32)),
    ("all-NaN audio", np.full(SR * 2, np.nan, dtype=np.float32)),
])
def test_lufs_is_none_not_non_finite_for_undefined_loudness(name, audio):
    pytest.importorskip("pyloudnorm")
    assert aq._integrated_lufs(audio, SR) is None
    m = aq.compute_metrics(audio, SR, with_lufs=True)
    assert m[aq.METRIC_LUFS] is None
    assert aq.analyze_audio(audio, SR)[aq.METRIC_LUFS] is None
    import json
    json.dumps({aq.METRIC_LUFS: m[aq.METRIC_LUFS]}, allow_nan=False)


def test_compute_metrics_skips_the_loudness_measure_unless_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(aq, "_integrated_lufs",
                        lambda *a: calls.append(a) or -20.0)
    m = aq.compute_metrics(_sine_plus_silence(), SR)
    assert calls == [] and m[aq.METRIC_LUFS] is None
    m = aq.compute_metrics(_sine_plus_silence(), SR, with_lufs=True)
    assert len(calls) == 1 and m[aq.METRIC_LUFS] == -20.0
    aq.analyze_audio(_sine_plus_silence(), SR)
    assert len(calls) == 2


def test_fmt_lufs_matches_its_neighbours_and_says_na_without_a_value():
    assert aq.fmt_lufs(-14.04) == "-14.0 LUFS"
    assert aq.fmt_lufs(None) == "n/a"
    assert "BS.1770" in aq.LUFS_HELP and "pyloudnorm" in aq.LUFS_HELP

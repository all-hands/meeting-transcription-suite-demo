from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str((Path(__file__).resolve().parents[1]
                        / "engine").resolve()))

import processing  # noqa: E402  (webapp Lab)
import transcribe_meeting  # noqa: E402  (engine CLI)
from audio_filters import noise_gate  # noqa: E402  (canonical)


def _speech_like(sr: int = 16000, seconds: float = 3.0):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    sig = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    quiet = (t % 1.0) > 0.6
    sig[quiet] *= 0.001
    core = ((t % 1.0) > 0.75) & ((t % 1.0) < 0.85)
    return sig, core


def test_lab_and_cli_gates_are_one_gate():
    audio, _ = _speech_like()
    lab = processing.noise_gate(audio, 16000, threshold_db=-30.0)
    cli = transcribe_meeting.noise_gate_audio(
        torch_tensor(audio), 16000, threshold_db=-30.0)
    assert np.allclose(lab, cli.squeeze(0).numpy(), atol=1e-6)
    assert np.allclose(lab, noise_gate(audio, 16000, threshold_db=-30.0),
                       atol=0.0)


def test_cli_gate_is_soft_not_zeroing():
    audio, quiet_region = _speech_like()
    out = transcribe_meeting.noise_gate_audio(
        torch_tensor(audio), 16000, threshold_db=-30.0).squeeze(0).numpy()
    quiet_out = np.abs(out[quiet_region])
    assert quiet_out.max() > 0.0
    assert np.all(quiet_out <= np.abs(audio[quiet_region]) * 0.02 + 1e-9)


def test_normalize_matches_across_the_boundary():
    audio, _ = _speech_like()
    audio = audio * 0.005
    lab = processing.normalize_audio(audio, 16000, target_db=-3.0)
    cli = transcribe_meeting.normalize_audio(
        torch_tensor(audio), target_db=-3.0).squeeze(0).numpy()
    assert np.allclose(lab, cli, atol=1e-6)
    assert abs(20 * np.log10(np.abs(lab).max()) - (-3.0)) < 0.1


def torch_tensor(audio: np.ndarray):
    import torch
    return torch.from_numpy(audio).unsqueeze(0)


def test_missing_noisereduce_keeps_the_pip_hint(monkeypatch):
    import audio_filters

    def _raise(*_a, **_k):
        raise ImportError("no backend named noisereduce")

    monkeypatch.setattr(audio_filters, "reduce_noise_audio", _raise)
    audio, _ = _speech_like()
    try:
        processing.reduce_noise_audio(audio, 16000)
        raised = False
    except ImportError as exc:
        raised = "pip install noisereduce" in str(exc)
    assert raised


import inspect  # noqa: E402

import audio_filters  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from pipeline_settings import SCALARS  # noqa: E402
from processing import (AXIS_ATTACK_MS, AXIS_CUTOFF_HZ, AXIS_HOLD_MS,  # noqa: E402
                        AXIS_NOISE_PROFILE_SEC, AXIS_PROP_DECREASE,
                        AXIS_RATIO, AXIS_REDUCTION_DB, AXIS_RELEASE_MS,
                        AXIS_TARGET_DB, AXIS_THRESHOLD_DB, STEP_COMP,
                        STEP_DEFAULTS, STEP_GATE, STEP_HP, STEP_NORM, STEP_NR,
                        TranscribeSpec)

CHAIN = [STEP_HP, STEP_NORM, STEP_GATE, STEP_NR, STEP_COMP]

TUNED = {
    (STEP_HP, AXIS_CUTOFF_HZ):          (120.0, "hp_cutoff_hz"),
    (STEP_NORM, AXIS_TARGET_DB):        (-6.0, "target_db"),
    (STEP_COMP, AXIS_THRESHOLD_DB):     (-25.0, "compress_threshold_db"),
    (STEP_COMP, AXIS_RATIO):            (4.0, "compress_ratio"),
    (STEP_COMP, AXIS_ATTACK_MS):        (10.0, "compress_attack_ms"),
    (STEP_COMP, AXIS_RELEASE_MS):       (400.0, "compress_release_ms"),
    (STEP_GATE, AXIS_THRESHOLD_DB):     (-45.0, "gate_threshold_db"),
    (STEP_GATE, AXIS_HOLD_MS):          (250.0, "gate_hold_ms"),
    (STEP_GATE, AXIS_REDUCTION_DB):     (20.0, "gate_reduction_db"),
    (STEP_NR, AXIS_PROP_DECREASE):      (0.5, "nr_prop_decrease"),
    (STEP_NR, AXIS_NOISE_PROFILE_SEC):  (1.5, "nr_profile_seconds"),
}


def _cli_kwargs(spec: TranscribeSpec) -> dict:
    argv = spec.to_argv()
    args = transcribe_meeting.build_parser().parse_args(argv[3:])
    return transcribe_meeting.preprocess_kwargs(args)


def test_the_tuned_table_covers_every_lab_axis():
    assert set(SCALARS.values()) <= set(TUNED)
    assert (STEP_GATE, AXIS_REDUCTION_DB) in TUNED
    for (step, axis), (value, _kw) in TUNED.items():
        assert value != STEP_DEFAULTS[step][axis], (step, axis)


@pytest.mark.parametrize("step_axis", sorted(TUNED))
def test_a_tuned_axis_survives_spec_argv_and_the_clis_argparse(step_axis):
    step, axis = step_axis
    value, kwarg = TUNED[step_axis]
    spec = TranscribeSpec("a.wav", steps=list(CHAIN), no_diarize=True,
                          params={step: {axis: value}})
    kwargs = _cli_kwargs(spec)
    assert kwargs[kwarg] == value
    base = _cli_kwargs(TranscribeSpec("a.wav", steps=list(CHAIN), no_diarize=True))
    assert {k: v for k, v in kwargs.items() if base[k] != v} == {kwarg: value}


def test_a_default_axis_adds_no_flag_and_a_step_not_run_carries_none():
    default = TranscribeSpec("a.wav", steps=list(CHAIN), no_diarize=True,
                             params={s: dict(d) for s, d in STEP_DEFAULTS.items()})
    plain = TranscribeSpec("a.wav", steps=list(CHAIN), no_diarize=True)
    assert default.to_argv() == plain.to_argv()
    params = {step: {axis: v} for (step, axis), (v, _k) in TUNED.items()}
    off = TranscribeSpec("a.wav", steps=[STEP_HP, STEP_NORM], no_diarize=True,
                         params=params)
    assert not any(tok.startswith(("--gate", "--nr-", "--compress"))
                   for tok in off.to_argv())


def test_cli_defaults_come_from_audio_filters_not_a_second_copy():
    kwargs = _cli_kwargs(TranscribeSpec("a.wav", steps=list(CHAIN),
                                        no_diarize=True))
    sig = inspect.signature(transcribe_meeting.preprocess_audio).parameters
    for name, value in kwargs.items():
        if name.startswith("do_") or name == "save_preprocessed":
            continue
        assert sig[name].default == value, name
    assert STEP_DEFAULTS[STEP_GATE][AXIS_REDUCTION_DB] == \
        audio_filters.DEFAULT_GATE_REDUCTION_DB
    assert STEP_DEFAULTS[STEP_NR][AXIS_NOISE_PROFILE_SEC] == \
        audio_filters.DEFAULT_NR_PROFILE_SEC


def _room_tone_then_speech(sr: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(7)
    tone = 0.004 * rng.standard_normal(2 * sr)
    t = np.arange(2 * sr) / sr
    voiced = (0.4 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t))
              + 0.004 * rng.standard_normal(2 * sr))
    return np.concatenate([tone, voiced]).astype(np.float32)


def test_cli_chain_with_every_tuned_flag_equals_the_lab_chain(tmp_path):
    pytest.importorskip("noisereduce")
    sr = 16000
    audio = _room_tone_then_speech(sr)
    wav = tmp_path / "in.wav"
    sf.write(str(wav), audio, sr, subtype="FLOAT")

    params = {step: {} for step in CHAIN}
    for (step, axis), (value, _kw) in TUNED.items():
        params[step][axis] = value
    spec = TranscribeSpec(str(wav), steps=list(CHAIN), no_diarize=True,
                          params=params)

    waveform, out_sr, _ = transcribe_meeting.preprocess_audio(
        str(wav), **_cli_kwargs(spec))
    cli = waveform.squeeze(0).numpy()
    lab = processing._apply_chain(audio.copy(), sr, list(CHAIN), params)

    assert out_sr == sr and cli.dtype == np.float32 and lab.dtype == np.float32
    assert cli.shape == lab.shape
    assert np.allclose(cli, lab, atol=1e-6)
    default = processing._apply_chain(audio.copy(), sr, list(CHAIN), {})
    assert not np.allclose(lab, default, atol=1e-3)


def _reported(out: str, pattern: str) -> float:
    import re
    m = re.search(pattern, out)
    assert m, out
    return float(m.group(1))


def test_filters_hand_back_their_own_gain_and_mask_on_request():
    audio, _ = _speech_like()
    plain = audio_filters.compress_audio(audio, 16000, threshold_db=-30.0)
    out, gain = audio_filters.compress_audio(
        audio, 16000, threshold_db=-30.0, return_gain=True)
    assert np.array_equal(out, plain)
    assert gain.shape == audio.shape and gain.max() <= 1.0 and gain.min() < 1.0
    assert np.array_equal(out, (audio * gain).astype(np.float32))

    plain = audio_filters.noise_gate(audio, 16000, threshold_db=-30.0)
    out, open_ = audio_filters.noise_gate(
        audio, 16000, threshold_db=-30.0, return_mask=True)
    assert np.array_equal(out, plain)
    assert open_.dtype == bool and 0 < open_.mean() < 1


def test_compressor_report_comes_from_the_applied_gain_even_with_exact_zeros(capsys):
    audio, _ = _speech_like()
    audio = audio.copy()
    audio[::5] = 0.0
    transcribe_meeting.compress_audio(torch_tensor(audio), 16000,
                                      threshold_db=-30.0)
    shown = _reported(capsys.readouterr().out, r"gain reduction ~([\d.]+) dB")
    _, gain = audio_filters.compress_audio(
        audio, 16000, threshold_db=-30.0, return_gain=True)
    above = gain < 1.0
    expected = float(-20 * np.log10(np.mean(gain[above]) + audio_filters.DB_EPS))
    assert shown == pytest.approx(expected, abs=0.05)
    old_ratio = np.where(above, (audio * gain) / (audio + 1e-10), 1.0)
    old = float(-20 * np.log10(np.mean(old_ratio[above]) + 1e-10))
    assert old > shown + 0.5


def test_gate_report_comes_from_the_filters_own_mask(capsys):
    audio, _ = _speech_like()
    transcribe_meeting.noise_gate_audio(torch_tensor(audio), 16000,
                                        threshold_db=-30.0, hold_ms=250.0)
    shown = _reported(capsys.readouterr().out, r"([\d.]+)% of audio gated")
    _, open_ = audio_filters.noise_gate(
        audio, 16000, threshold_db=-30.0, hold_ms=250.0, return_mask=True)
    assert shown == pytest.approx(100.0 * (1.0 - open_.mean()), abs=0.05)


def test_the_cli_computes_each_envelope_once(monkeypatch):
    calls = []
    real = audio_filters.uniform_filter1d

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(audio_filters, "uniform_filter1d", counting)
    audio, _ = _speech_like()
    transcribe_meeting.compress_audio(torch_tensor(audio), 16000)
    assert len(calls) == 1
    transcribe_meeting.noise_gate_audio(torch_tensor(audio), 16000)
    assert len(calls) == 2


def test_noise_reduction_says_skipped_when_the_recording_is_no_longer_than_the_profile(capsys):
    audio = (0.1 * np.random.default_rng(1).standard_normal(8000)).astype(np.float32)
    wave = torch_tensor(audio)
    out = transcribe_meeting.reduce_noise(wave, 16000)
    log = capsys.readouterr().out
    assert out is wave
    assert "skipping noise reduction" in log
    assert "Noise reduction applied" not in log
    pytest.importorskip("noisereduce")
    long_wave = torch_tensor(np.tile(audio, 3))
    out = transcribe_meeting.reduce_noise(long_wave, 16000)
    assert "Noise reduction applied" in capsys.readouterr().out
    assert out is not long_wave


def _quiet_meeting(sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    loud = rng.normal(0, audio_filters.db_to_linear(-30), sr * 5)
    quiet = rng.normal(0, audio_filters.db_to_linear(-48), sr * 5)
    audio = np.concatenate([loud, quiet]).astype(np.float32)
    audio[100] = audio_filters.db_to_linear(-3)
    return audio


def test_gate_guard_keeps_a_quiet_speaker_open():
    audio = _quiet_meeting()
    safe = audio_filters.speech_safe_gate_threshold(audio, 16000, -40.0)
    assert safe < -48.0
    _, gate_open = noise_gate(audio, 16000, threshold_db=safe, return_mask=True)
    assert gate_open[16000 * 5:].mean() > 0.95


def test_gate_guard_leaves_a_threshold_under_the_speech_band_alone():
    rng = np.random.default_rng(1)
    speech = rng.normal(0, audio_filters.db_to_linear(-20), 16000 * 5)
    silence = np.zeros(16000 * 5)
    audio = np.concatenate([speech, silence]).astype(np.float32)
    assert audio_filters.speech_safe_gate_threshold(audio, 16000, -40.0) == -40.0
    assert audio_filters.speech_safe_gate_threshold(np.zeros(16000, np.float32), 16000, -40.0) == -40.0


def test_cli_gate_applies_the_guard_and_says_so(capsys):
    audio = _quiet_meeting()
    out = transcribe_meeting.noise_gate_audio(torch_tensor(audio), 16000, threshold_db=-40.0)
    assert "would cut into speech" in capsys.readouterr().out
    quiet_half = out.squeeze(0).numpy()[16000 * 5:]
    assert np.allclose(quiet_half, audio[16000 * 5:])

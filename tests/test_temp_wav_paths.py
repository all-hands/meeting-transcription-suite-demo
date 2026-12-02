from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import transcribe_meeting  # noqa: E402
from torch_helpers import temp_wav_path  # noqa: E402


def test_temp_wav_path_is_unique_and_tagged():
    a, b = temp_wav_path("transcribe_input_x"), temp_wav_path("transcribe_input_x")
    try:
        assert a != b
        assert Path(a).name.startswith("_transcribe_input_x_") and a.endswith(".wav")
        assert os.path.exists(a) and os.path.exists(b)
    finally:
        os.remove(a)
        os.remove(b)


def test_same_recording_gets_two_input_files():
    wave = torch.zeros(1, 1600)
    a = transcribe_meeting.save_waveform_for_backend(wave, 16000, "/x/meeting.wav")
    b = transcribe_meeting.save_waveform_for_backend(wave, 16000, "/x/meeting.wav")
    try:
        assert a != b
        os.remove(a)
        assert os.path.getsize(b) > 0
    finally:
        for p in (a, b):
            if os.path.exists(p):
                os.remove(p)

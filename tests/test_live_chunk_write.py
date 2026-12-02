import numpy as np
import pytest
import soundfile as sf

import live_windows as lw


def _audio(n=1600):
    return (np.linspace(-0.5, 0.5, n)).astype(np.float32)


def test_chunk_write_refuses_a_preplaced_symlink_and_leaves_its_target(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"not audio, must survive")
    chunk = tmp_path / "chunk_0000.wav"
    chunk.symlink_to(victim)

    with pytest.raises(OSError):
        lw._write_chunk_wav(chunk, _audio(), 16000)

    assert chunk.is_symlink()
    assert victim.read_bytes() == b"not audio, must survive"


def test_chunk_write_overwrites_a_regular_file_with_the_same_wav(tmp_path):
    chunk = tmp_path / "chunk_0000.wav"
    chunk.write_bytes(b"old session leftovers" * 100)
    audio = _audio()

    lw._write_chunk_wav(chunk, audio, 16000)

    data, sr = sf.read(str(chunk), dtype="float32")
    assert sr == 16000
    assert data.shape == audio.shape
    assert np.allclose(data, audio, atol=1e-3)

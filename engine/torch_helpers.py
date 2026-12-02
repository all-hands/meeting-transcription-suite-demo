import os
import tempfile

import torch
import torchaudio


def save_wav(path: str, waveform: torch.Tensor, sr: int) -> None:
    import soundfile as sf
    sf.write(path, waveform.detach().cpu().numpy().T, sr, subtype="FLOAT")


def temp_wav_path(tag: str) -> str:
    fd, path = tempfile.mkstemp(prefix=f"_{tag}_", suffix=".wav")
    os.close(fd)
    return path


def free_gpu(*objects) -> None:
    import gc
    del objects
    gc.collect()
    try:
        import torch  # noqa: WPS433  # local import: torch may not exist in subprocess context
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def release_chunk_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_audio(path: str, target_sr: int = 16000) -> tuple[torch.Tensor, int]:
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    return waveform, target_sr

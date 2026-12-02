#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

import audio_filters as _afilters
from transcript_formats import Segment, format_timestamp
import transcript_formats as _tf
from torch_helpers import load_audio, save_wav, temp_wav_path
from asr_backends import BACKENDS
from diarization_adapters import DIARIZATION_ADAPTERS, DiarizationParams, pyannote_turns

_REEXPORTED = (format_timestamp,)

def _preload_cuda_libs():
    import ctypes
    import site
    from pathlib import Path

    site_packages = [Path(p) for p in site.getsitepackages()]
    site_packages.append(Path(site.getusersitepackages()))

    for sp in site_packages:
        cu12_cublas = sp / "nvidia" / "cublas" / "lib" / "libcublas.so.12"
        if cu12_cublas.exists():
            try:
                ctypes.CDLL(str(cu12_cublas), mode=ctypes.RTLD_GLOBAL)
                return
            except OSError as e:
                print(f"[preload] {cu12_cublas.name}: {e}")

_preload_cuda_libs()


def _shim_numpy_sctypes():
    import numpy as np
    if hasattr(np, "sctypes"):
        return
    np.sctypes = {
        "int":     [np.int8, np.int16, np.int32, np.int64],
        "uint":    [np.uint8, np.uint16, np.uint32, np.uint64],
        "float":   [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others":  [bool, object, bytes, str, np.void],
    }

_shim_numpy_sctypes()


@dataclass
class TranscriptionResult:
    segments: list[Segment] = field(default_factory=list)
    full_text: str = ""
    backend: str = ""
    duration_seconds: float = 0.0
    processing_time: float = 0.0


VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".webm", ".m4v", ".flv",
    ".mpeg", ".mpg", ".3gp", ".ts", ".mts", ".m2ts", ".vob",
}

def _is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def _extract_audio_from_video(video_path: str, output_path: str | None = None) -> str:
    import subprocess

    made_temp = output_path is None
    if made_temp:
        stem = Path(video_path).stem
        output_path = temp_wav_path(f"extracted_audio_{stem}")

    print(f"[video] Extracting audio from: {Path(video_path).name}")
    print(f"[video] Output: {output_path}")

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_path,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                output_path,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed to extract audio:\n{result.stderr[:500]}"
            )
        print("[video] Audio extraction complete")
        return output_path

    except FileNotFoundError:
        if made_temp:
            os.remove(output_path)
        raise RuntimeError(
            "ffmpeg not found. Install it to process video files:\n"
            "  Debian/Ubuntu:  apt install ffmpeg\n"
            "  Fedora:         dnf install ffmpeg\n"
            "  macOS:          brew install ffmpeg\n"
            "  other systems:  your package manager's ffmpeg package"
        )
    except BaseException:
        if made_temp and os.path.exists(output_path):
            os.remove(output_path)
        raise


def ensure_audio_file(path: str) -> tuple[str, bool]:
    if _is_video_file(path):
        extracted = _extract_audio_from_video(path)
        return extracted, True
    return path, False


def normalize_audio(
    waveform: torch.Tensor,
    target_db: float = _afilters.DEFAULT_TARGET_DB,
) -> torch.Tensor:
    peak = waveform.abs().max()
    if peak < 1e-8:
        print("[preprocess] Warning: audio appears to be silent — skipping normalization")
        return waveform

    normalized = torch.from_numpy(_afilters.normalize_audio(
        waveform.squeeze(0).numpy(), sr=16000, target_db=target_db,
    )).unsqueeze(0)

    gain_db = 20 * torch.log10(
        torch.tensor((normalized.abs().max() / peak).item())).item()
    print(f"[preprocess] Normalization: peak was {20 * torch.log10(peak).item():.1f} dBFS "
          f"→ applied {gain_db:+.1f} dB gain → target {target_db:.1f} dBFS")
    return normalized


def highpass_filter(
    waveform: torch.Tensor,
    sr: int,
    cutoff_hz: float = _afilters.DEFAULT_HP_CUTOFF_HZ,
    order: int = _afilters.DEFAULT_HP_ORDER,
) -> torch.Tensor:
    filtered = _afilters.highpass_filter(
        waveform.squeeze(0).numpy(), sr, cutoff_hz=cutoff_hz, order=order)
    print(f"[preprocess] High-pass filter applied: cutoff {cutoff_hz:.0f} Hz, order {order}")
    return torch.from_numpy(filtered).unsqueeze(0)


def compress_audio(
    waveform: torch.Tensor,
    sr: int,
    threshold_db: float = _afilters.DEFAULT_COMP_THRESHOLD_DB,
    ratio: float = _afilters.DEFAULT_COMP_RATIO,
    attack_ms: float = _afilters.DEFAULT_COMP_ATTACK_MS,
    release_ms: float = _afilters.DEFAULT_COMP_RELEASE_MS,
) -> torch.Tensor:
    import numpy as np

    compressed, gain = _afilters.compress_audio(
        waveform.squeeze(0).numpy(), sr, threshold_db=threshold_db,
        ratio=ratio, attack_ms=attack_ms, release_ms=release_ms,
        return_gain=True)

    above = gain < 1.0
    gain_reduction_db = (float(-20 * np.log10(np.mean(gain[above]) + _afilters.DB_EPS))
                         if above.any() else 0.0)
    print(
        f"[preprocess] Compression applied: {threshold_db} dBFS threshold, {ratio:.1f}:1 ratio, "
        f"avg gain reduction ~{gain_reduction_db:.1f} dB"
    )
    return torch.from_numpy(compressed).unsqueeze(0)


def noise_gate_audio(
    waveform: torch.Tensor,
    sr: int,
    threshold_db: float = _afilters.DEFAULT_GATE_THRESHOLD_DB,
    hold_ms: float = _afilters.DEFAULT_GATE_HOLD_MS,
    reduction_db: float = _afilters.DEFAULT_GATE_REDUCTION_DB,
) -> torch.Tensor:
    audio = waveform.squeeze(0).numpy()
    safe_db = _afilters.speech_safe_gate_threshold(audio, sr, threshold_db)
    if safe_db < threshold_db:
        print(f"[preprocess] Noise gate threshold {threshold_db} dBFS would cut "
              f"into speech in this recording; using {safe_db} dBFS instead")
        threshold_db = safe_db
    gated, gate_open = _afilters.noise_gate(
        audio, sr, threshold_db=threshold_db,
        hold_ms=hold_ms, reduction_db=reduction_db, return_mask=True)

    gated_pct = 100.0 * (1.0 - gate_open.mean())
    print(f"[preprocess] Noise gate applied: {threshold_db} dBFS threshold, "
          f"-{abs(reduction_db):.0f} dB when closed, {gated_pct:.1f}% of audio gated")
    return torch.from_numpy(gated).unsqueeze(0)


def reduce_noise(
    waveform: torch.Tensor,
    sr: int,
    noise_profile_seconds: float = _afilters.DEFAULT_NR_PROFILE_SEC,
    prop_decrease: float = _afilters.DEFAULT_NR_PROP_DECREASE,
) -> torch.Tensor:
    audio_np = waveform.squeeze(0).numpy()
    noise_samples = int(noise_profile_seconds * sr)

    if noise_samples < 256 or noise_samples >= waveform.shape[1]:
        print("[preprocess] Audio too short to profile noise floor — skipping noise reduction")
        return waveform

    try:
        print(f"[preprocess] Noise reduction: profiling first {noise_profile_seconds:.1f}s as noise floor ...")
        reduced = _afilters.reduce_noise_audio(
            audio_np, sr, noise_profile_sec=noise_profile_seconds,
            prop_decrease=prop_decrease)
    except ImportError:
        print("[preprocess] noisereduce not installed — skipping noise reduction.")
        print("             Run: pip install noisereduce scipy")
        return waveform
    print("[preprocess] Noise reduction applied")
    return torch.from_numpy(reduced).unsqueeze(0)


def preprocess_audio(
    path: str,
    target_sr: int = 16000,
    do_highpass: bool = True,
    hp_cutoff_hz: float = _afilters.DEFAULT_HP_CUTOFF_HZ,
    do_noise_gate: bool = False,
    gate_threshold_db: float = _afilters.DEFAULT_GATE_THRESHOLD_DB,
    gate_hold_ms: float = _afilters.DEFAULT_GATE_HOLD_MS,
    gate_reduction_db: float = _afilters.DEFAULT_GATE_REDUCTION_DB,
    do_noise_reduce: bool = False,
    nr_profile_seconds: float = _afilters.DEFAULT_NR_PROFILE_SEC,
    nr_prop_decrease: float = _afilters.DEFAULT_NR_PROP_DECREASE,
    do_compress: bool = False,
    compress_threshold_db: float = _afilters.DEFAULT_COMP_THRESHOLD_DB,
    compress_ratio: float = _afilters.DEFAULT_COMP_RATIO,
    compress_attack_ms: float = _afilters.DEFAULT_COMP_ATTACK_MS,
    compress_release_ms: float = _afilters.DEFAULT_COMP_RELEASE_MS,
    do_normalize: bool = True,
    target_db: float = _afilters.DEFAULT_TARGET_DB,
    save_preprocessed: bool = False,
) -> tuple[torch.Tensor, int, Optional[str]]:
    print(f"[preprocess] Loading: {path}")
    waveform, sr = load_audio(path, target_sr)
    duration = waveform.shape[1] / sr
    print(f"[preprocess] Duration: {duration:.1f}s, sample rate: {sr} Hz")

    any_step = do_highpass or do_noise_gate or do_noise_reduce or do_compress or do_normalize

    if do_highpass:
        waveform = highpass_filter(waveform, sr, cutoff_hz=hp_cutoff_hz)

    if do_normalize:
        waveform = normalize_audio(waveform, target_db)

    if do_noise_gate:
        waveform = noise_gate_audio(
            waveform, sr, threshold_db=gate_threshold_db,
            hold_ms=gate_hold_ms, reduction_db=gate_reduction_db)

    if do_noise_reduce:
        waveform = reduce_noise(
            waveform, sr, noise_profile_seconds=nr_profile_seconds,
            prop_decrease=nr_prop_decrease)

    if do_compress:
        waveform = compress_audio(
            waveform, sr,
            threshold_db=compress_threshold_db,
            ratio=compress_ratio,
            attack_ms=compress_attack_ms,
            release_ms=compress_release_ms,
        )

    preprocessed_path = None
    if save_preprocessed and any_step:
        stem = Path(path).stem
        preprocessed_path = str(Path(path).parent / f"{stem}_preprocessed.wav")
        save_wav(preprocessed_path, waveform, sr)
        print(f"[preprocess] Saved preprocessed audio: {preprocessed_path}")

    return waveform, sr, preprocessed_path


def save_waveform_for_backend(
    waveform: torch.Tensor,
    sr: int,
    original_path: str,
) -> str:
    tmp_path = temp_wav_path(f"transcribe_input_{Path(original_path).stem}")
    save_wav(tmp_path, waveform, sr)
    return tmp_path


def output_text(segments: list[Segment], path: Optional[str] = None):
    text = _tf.write_txt(segments)
    if path:
        Path(path).write_text(text, encoding="utf-8")
        print(f"[output] Written to {path}")
    else:
        print(text)


def output_srt(segments: list[Segment], path: str):
    Path(path).write_text(_tf.write_srt(segments), encoding="utf-8")
    print(f"[output] SRT written to {path}")


def output_dialogue(segments: list[Segment], path: Optional[str] = None):
    text = _tf.write_dialogue(segments)
    if path:
        Path(path).write_text(text, encoding="utf-8")
        print(f"[output] Dialogue written to {path}")
    else:
        print(text)


def output_json(segments: list[Segment], path: str):
    Path(path).write_text(_tf.write_json(segments), encoding="utf-8")
    print(f"[output] JSON written to {path}")


def output_vtt(segments: list[Segment], path: str):
    Path(path).write_text(_tf.write_vtt(segments), encoding="utf-8")
    print(f"[output] VTT written to {path}")


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, separators=(",", ":")),
          flush=True)


def run_estimation(
    audio_path: str,
    backend_fn,
    backend_kwargs: dict,
    diar_params: DiarizationParams | None = None,
) -> None:
    waveform, sr = load_audio(audio_path, target_sr=16000)
    total_s = waveform.shape[1] / sr
    probe_s = min(10.0, total_s)
    probe = waveform[:, : int(probe_s * sr)]
    probe_path = save_waveform_for_backend(probe, sr, audio_path)
    try:
        print(f"\n[estimate] Probe: {probe_s:.0f} s of {total_s:.0f} s total")
        emit("probe_start", probe_seconds=round(probe_s, 1),
             total_seconds=round(total_s, 1))
        t0 = time.time()
        backend_fn(probe_path, **backend_kwargs)
        asr_probe_s = time.time() - t0
        print(f"[estimate] ASR probe took {asr_probe_s:.1f} s")
        emit("probe_asr_done", seconds=round(asr_probe_s, 1))

        diar_probe_s = 0.0
        if diar_params and probe_s >= 5:
            t0 = time.time()
            pyannote_turns(probe_path, diar_params)
            diar_probe_s = time.time() - t0
            print(f"[estimate] Diarization probe took {diar_probe_s:.1f} s")
            emit("probe_diarization_done", seconds=round(diar_probe_s, 1))

        scale = total_s / probe_s
        est_asr = asr_probe_s * scale
        est_diar = diar_probe_s * scale
        print(
            f"\n[estimate] Estimated total: {est_asr + est_diar:.0f} s "
            f"({(est_asr + est_diar) / 60:.1f} min) for {total_s / 60:.1f} min of audio "
            f"(ASR ~{est_asr:.0f} s, diarization ~{est_diar:.0f} s)"
        )
        emit("estimate", total_seconds=round(est_asr + est_diar, 1),
             asr_seconds=round(est_asr, 1), diarization_seconds=round(est_diar, 1),
             audio_minutes=round(total_s / 60, 1))
    finally:
        if probe_path != audio_path and Path(probe_path).exists():
            os.remove(probe_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe_meeting.py",
        description=(
            "Multi-Speaker Meeting Transcription Pipeline\n"
            "ASR + optional pyannote speaker diarization, with audio preprocessing."
        ),
        epilog=(
            "Model comparison — Open ASR Leaderboard 2026:\n\n"
            "  ┌──────────────────┬──────────┬──────────┬──────────┬─────────────────┬──────────────────────────┐\n"
            "  │ Backend          │ WER (EN) │ RTFx     │ VRAM     │ License         │ Install                  │\n"
            "  ├──────────────────┼──────────┼──────────┼──────────┼─────────────────┼──────────────────────────┤\n"
            "  │ canary_qwen      │  5.63%   │ 418×     │ ~6 GB    │ CC-BY-4.0       │ pip install 'nemo_toolkit>=2.5.0' │\n"
            "  │ canary (1b-flash)│  6.35%   │ ~1045×   │ ~4-6 GB  │ CC-BY-4.0       │ pip install nemo_toolkit[asr] │\n"
            "  │ canary (180m-flash)│ 7.12%  │ 1233×    │ ~1-2 GB  │ CC-BY-4.0       │ (same; --canary-model …) │\n"
            "  │ canary (1b)      │  ~6-7%   │ ~250×    │ ~4-6 GB  │ CC-BY-NC-4.0 (non-commercial) │ (same; --canary-model …) │\n"
            "  │ granite (3.3-8b) │  5.85%   │ n/a      │ ~16 GB   │ Apache 2.0      │ pip install transformers accelerate peft │\n"
            "  │ granite (3.3-2b) │  6.00%   │ n/a      │ ~6 GB    │ Apache 2.0      │ (same)                   │\n"
            "  │ granite (4.1-2b+)│  5.71%   │ n/a      │ ~6 GB    │ Apache 2.0      │ transformers>=5.8 (same) │\n"
            "  │ voxtral          │  ~5-6%   │ n/a      │ ~9.5 GB  │ Apache 2.0      │ pip install transformers │\n"
            "  │ parakeet         │  ~6-7%   │ >2000×   │ ~2-3 GB  │ CC-BY-4.0       │ pip install nemo_toolkit[asr] │\n"
            "  │ moonshine (base) │  9.99%   │ 565×     │ <1 GB    │ MIT             │ pip install transformers │\n"
            "  │ faster_whisper   │  7.4%    │ 4× win   │ ~6 GB    │ MIT/Apache      │ pip install faster-whisper │\n"
            "  │   (large-v3-turbo) │ 7.75% │ 6× win  │ ~6 GB   │ MIT             │ (same)                   │\n"
            "  │   (distil-large-v3)│ ~7.5% │ 6× win  │ ~5 GB   │ MIT             │ (same, EN only)          │\n"
            "  │ whisper          │  ~7-10%  │ 1× base  │ ~6 GB    │ MIT             │ pip install openai-whisper │\n"
            "  └──────────────────┴──────────┴──────────┴──────────┴─────────────────┴──────────────────────────┘\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio", help="Path to audio/video file (WAV, MP3, FLAC, MP4, MKV, AVI, etc. — video files have audio extracted via ffmpeg)")
    parser.add_argument(
        "-b", "--backend", type=str,
        choices=list(BACKENDS.keys()),
        default="parakeet",
        help="ASR backend (default: parakeet). See --help epilog for the comparison table.",
    )
    parser.add_argument(
        "-n", "--num-speakers", type=int, default=None,
        help="Exact number of speakers, if known (helps pyannote clustering).",
    )
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument(
        "--language", type=str, default=None,
        help="Language hint for ASR backends that support it (e.g. 'en', 'de').",
    )
    parser.add_argument(
        "--hf-token", type=str,
        default=os.environ.get("HF_TOKEN", ""),
        help="HuggingFace token for gated pyannote diarization models (or set HF_TOKEN).",
    )
    parser.add_argument(
        "--diar-backend", type=str, choices=list(DIARIZATION_ADAPTERS),
        default="whisperx",
        help="Diarization method (default: whisperx).",
    )
    parser.add_argument(
        "--diar-model", type=str,
        default="pyannote/speaker-diarization-community-1",
        help="Diarization model id (whisperx/pyannote: HF pipeline id).",
    )
    parser.add_argument(
        "--vad-min-dur-on", type=float, default=0.0,
        help="VAD: minimum speech-segment duration in seconds (0 = pipeline default).",
    )
    parser.add_argument(
        "--vad-min-dur-off", type=float, default=0.0,
        help="VAD: minimum inter-speech silence in seconds (0 = pipeline default).",
    )
    parser.add_argument(
        "--clust-threshold", type=float, default=None,
        help="Agglomerative-clustering threshold override (None = pipeline default).",
    )
    parser.add_argument(
        "--min-cluster-size", type=int, default=None,
        help="Minimum cluster size override (None = pipeline default).",
    )
    parser.add_argument(
        "--max-duration", type=float, default=None,
        help="Trim the input audio to this many seconds before transcribing.",
    )
    parser.add_argument("--no-diarize", action="store_true", help="Skip diarization")
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output path; format picked from extension (.txt/.srt/.vtt/.json/.dialogue). Default: alongside input.",
    )
    parser.add_argument(
        "--whisper-model", type=str, default="turbo",
        help="Whisper model size for the whisper backend (turbo/large/medium/small/base/tiny).",
    )
    parser.add_argument(
        "--fw-model", type=str, default="large-v3-turbo",
        choices=["large-v3-turbo", "large-v3", "distil-large-v3", "medium", "small", "base", "tiny"],
        help="Model for the faster_whisper backend (default: large-v3-turbo).",
    )
    parser.add_argument(
        "--granite-model", type=str, default="ibm-granite/granite-speech-3.3-2b",
        help=(
            "HuggingFace model id for the granite backend. "
            "Default: ibm-granite/granite-speech-3.3-2b (~6 GB VRAM, 6.00%% WER). "
            "Use ibm-granite/granite-speech-3.3-8b for ~0.15%% better WER if you "
            "have >16 GB VRAM, or ibm-granite/granite-speech-4.1-2b-plus for newer "
            "(requires transformers >= 5.8)."
        ),
    )
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help=(
            "Let the granite backend run Python shipped in the model repo "
            "(trust_remote_code=True). Off by default: a model id names code "
            "that runs in this process."
        ),
    )
    parser.add_argument(
        "--canary-model", type=str, default="nvidia/canary-1b-flash",
        help=(
            "NeMo model id for the canary backend. "
            "Default: nvidia/canary-1b-flash (CC-BY-4.0, EN/DE/FR/ES). Other options: "
            "nvidia/canary-180m-flash (tiny + 1233 RTFx, 7.12%% WER, EN/DE/FR/ES), "
            "nvidia/canary-1b (CC-BY-NC-4.0, non-commercial use only)."
        ),
    )
    parser.add_argument(
        "--canary-qwen-model", type=str, default="nvidia/canary-qwen-2.5b",
        help="NeMo SALM model id for the canary_qwen backend (default: nvidia/canary-qwen-2.5b).",
    )
    parser.add_argument(
        "--moonshine-model", type=str, default="UsefulSensors/moonshine-base",
        help=(
            "HuggingFace model id for the moonshine backend. "
            "Options: UsefulSensors/moonshine-base (61M, default), "
            "UsefulSensors/moonshine-tiny (27M, fastest)."
        ),
    )
    preprocess_group = parser.add_argument_group(
        "Preprocessing",
        "Audio cleanup applied before ASR. All steps are ON by default except "
        "noise gate, noise reduction and compression.",
    )
    preprocess_group.add_argument(
        "--no-highpass", action="store_true",
        help="Skip the 80 Hz high-pass filter.",
    )
    preprocess_group.add_argument(
        "--hp-cutoff", type=float, default=_afilters.DEFAULT_HP_CUTOFF_HZ,
        help=f"High-pass cutoff in Hz (default: {_afilters.DEFAULT_HP_CUTOFF_HZ}).",
    )
    preprocess_group.add_argument(
        "--no-normalize", action="store_true",
        help="Skip peak/LOUDNESS normalization.",
    )
    preprocess_group.add_argument(
        "--target-db", type=float, default=_afilters.DEFAULT_TARGET_DB,
        help=f"Normalization target in dBFS (default: {_afilters.DEFAULT_TARGET_DB}).",
    )
    preprocess_group.add_argument(
        "--compress", action="store_true",
        help="Apply dynamic-range compression before normalization.",
    )
    preprocess_group.add_argument(
        "--compress-threshold", type=float,
        default=_afilters.DEFAULT_COMP_THRESHOLD_DB,
        help=f"Compressor threshold in dBFS (default: {_afilters.DEFAULT_COMP_THRESHOLD_DB}).",
    )
    preprocess_group.add_argument(
        "--compress-ratio", type=float, default=_afilters.DEFAULT_COMP_RATIO,
        help=f"Compressor ratio (default: {_afilters.DEFAULT_COMP_RATIO}).",
    )
    preprocess_group.add_argument(
        "--compress-attack-ms", type=float,
        default=_afilters.DEFAULT_COMP_ATTACK_MS,
        help=f"Compressor attack in ms (default: {_afilters.DEFAULT_COMP_ATTACK_MS}).",
    )
    preprocess_group.add_argument(
        "--compress-release-ms", type=float,
        default=_afilters.DEFAULT_COMP_RELEASE_MS,
        help=f"Compressor release in ms (default: {_afilters.DEFAULT_COMP_RELEASE_MS}).",
    )
    preprocess_group.add_argument(
        "--noise-gate", action="store_true",
        help="Apply a noise gate to drop low-level background noise.",
    )
    preprocess_group.add_argument(
        "--gate-threshold", type=float,
        default=_afilters.DEFAULT_GATE_THRESHOLD_DB,
        help=f"Noise-gate threshold in dBFS (default: {_afilters.DEFAULT_GATE_THRESHOLD_DB}).",
    )
    preprocess_group.add_argument(
        "--gate-hold-ms", type=float, default=_afilters.DEFAULT_GATE_HOLD_MS,
        help=f"Noise-gate hold in ms (default: {_afilters.DEFAULT_GATE_HOLD_MS}).",
    )
    preprocess_group.add_argument(
        "--gate-reduction-db", type=float,
        default=_afilters.DEFAULT_GATE_REDUCTION_DB,
        help=f"Attenuation in dB while the gate is closed (default: {_afilters.DEFAULT_GATE_REDUCTION_DB}).",
    )
    preprocess_group.add_argument(
        "--noise-reduce", action="store_true",
        help="Apply spectral noise reduction (noisereduce) — slow on long files.",
    )
    preprocess_group.add_argument(
        "--nr-prop-decrease", type=float,
        default=_afilters.DEFAULT_NR_PROP_DECREASE,
        help=f"Noise-reduction strength, 0-1 (default: {_afilters.DEFAULT_NR_PROP_DECREASE}).",
    )
    preprocess_group.add_argument(
        "--nr-profile-sec", type=float, default=_afilters.DEFAULT_NR_PROFILE_SEC,
        help=f"Seconds at the start profiled as the noise floor (default: {_afilters.DEFAULT_NR_PROFILE_SEC}).",
    )
    preprocess_group.add_argument(
        "--save-preprocessed", action="store_true",
        help="Keep the preprocessed WAV next to the input instead of deleting it.",
    )
    parser.add_argument(
        "--estimate", action="store_true",
        help="Run a 10-second test on the selected model and extrapolate the total transcription time.",
    )

    return parser


def preprocess_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        do_highpass=not args.no_highpass,
        hp_cutoff_hz=args.hp_cutoff,
        do_noise_gate=args.noise_gate,
        gate_threshold_db=args.gate_threshold,
        gate_hold_ms=args.gate_hold_ms,
        gate_reduction_db=args.gate_reduction_db,
        do_noise_reduce=args.noise_reduce,
        nr_profile_seconds=args.nr_profile_sec,
        nr_prop_decrease=args.nr_prop_decrease,
        do_compress=args.compress,
        compress_threshold_db=args.compress_threshold,
        compress_ratio=args.compress_ratio,
        compress_attack_ms=args.compress_attack_ms,
        compress_release_ms=args.compress_release_ms,
        do_normalize=not args.no_normalize,
        target_db=args.target_db,
        save_preprocessed=args.save_preprocessed,
    )


def main():
    args = build_parser().parse_args()

    if not Path(args.audio).exists():
        print(f"Error: audio file not found: {args.audio}", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()

    original_input = args.audio
    video_extracted = False
    if _is_video_file(args.audio):
        args.audio, video_extracted = ensure_audio_file(args.audio)

    do_highpass    = not args.no_highpass
    do_normalize   = not args.no_normalize
    do_noise_gate  = args.noise_gate
    do_noise_reduce = args.noise_reduce
    do_compress    = args.compress

    any_preprocessing = do_highpass or do_normalize or do_noise_gate or do_noise_reduce or do_compress

    if any_preprocessing:
        print(f"\n{'='*60}")
        print("  Preprocessing")
        steps = []
        if do_highpass:
            steps.append(f"high-pass {args.hp_cutoff:.0f} Hz")
        if do_noise_gate:
            steps.append(
                f"noise gate {args.gate_threshold:.0f} dBFS "
                f"(hold {args.gate_hold_ms:.0f} ms, -{abs(args.gate_reduction_db):.0f} dB)")
        if do_noise_reduce:
            steps.append(
                f"noise reduction (strength {args.nr_prop_decrease:.2f}, "
                f"profile {args.nr_profile_sec:.1f} s)")
        if do_compress:
            steps.append(
                f"compression {args.compress_threshold:.0f} dBFS {args.compress_ratio:.1f}:1 "
                f"(attack {args.compress_attack_ms:.0f} ms, release {args.compress_release_ms:.0f} ms)")
        if do_normalize:
            steps.append(f"normalize → {args.target_db:.1f} dBFS")
        print(f"  Steps: {' → '.join(steps)}")
        print(f"{'='*60}\n")

        waveform, sr, preprocessed_path = preprocess_audio(
            args.audio, **preprocess_kwargs(args))
        audio_for_asr = save_waveform_for_backend(waveform, sr, args.audio)
        audio_for_diar = audio_for_asr
    else:
        waveform, sr = load_audio(args.audio, target_sr=16000)
        audio_for_asr = save_waveform_for_backend(waveform, sr, args.audio)
        audio_for_diar = audio_for_asr

    if args.max_duration is not None and args.max_duration > 0:
        max_samples = int(args.max_duration * sr)
        if waveform.shape[1] > max_samples:
            original_dur = waveform.shape[1] / sr
            waveform = waveform[:, :max_samples]
            audio_for_asr = save_waveform_for_backend(waveform, sr, args.audio)
            audio_for_diar = audio_for_asr
            print(f"[trim] Trimmed audio from {original_dur:.1f}s to {args.max_duration:.1f}s")

    print(f"\n{'='*60}")
    print(f"  ASR Backend: {args.backend}")
    print(f"  Audio: {args.audio}")
    print(f"{'='*60}\n")

    backend = BACKENDS[args.backend]
    backend_fn = backend.fn
    backend_kwargs = backend.kwargs(args)

    if args.estimate:
        diar_params = None
        if not args.no_diarize and args.hf_token:
            diar_params = DiarizationParams(
                hf_token=args.hf_token,
                num_speakers=args.num_speakers,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
                model=args.diar_model,
            )
        run_estimation(audio_for_asr, backend_fn, backend_kwargs, diar_params=diar_params)
        if audio_for_asr != args.audio and Path(audio_for_asr).exists():
            os.remove(audio_for_asr)
        return []

    asr_segments = backend_fn(audio_for_asr, **backend_kwargs)

    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        free_before, total = torch.cuda.mem_get_info()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info()
        print(
            f"[gpu] Reclaimed {(free_after - free_before) / 1e9:+.2f} GB before next stage  "
            f"(now {free_after / 1e9:.2f} / {total / 1e9:.2f} GB free)",
            flush=True,
        )

    if not args.no_diarize:
        if not args.hf_token:
            print(
                "\nWarning: No HuggingFace token provided. Set HF_TOKEN env var or use --hf-token.",
                file=sys.stderr,
            )
            print("Skipping diarization.\n", file=sys.stderr)
            final_segments = asr_segments
        else:
            print(f"\n{'='*60}", flush=True)
            print(f"  Diarization: {args.diar_backend} ({args.diar_model})", flush=True)
            if args.num_speakers:
                print(f"  Speakers: {args.num_speakers} (exact)", flush=True)
            elif args.min_speakers or args.max_speakers:
                print(f"  Speakers: {args.min_speakers or '?'} - {args.max_speakers or '?'}", flush=True)
            else:
                print("  Speakers: auto-detect", flush=True)
            print(f"{'='*60}\n", flush=True)

            params = DiarizationParams(
                hf_token=args.hf_token,
                num_speakers=args.num_speakers,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
                model=args.diar_model,
                language=args.language,
                vad_min_dur_on=args.vad_min_dur_on,
                vad_min_dur_off=args.vad_min_dur_off,
                clust_threshold=args.clust_threshold,
                min_cluster_size=args.min_cluster_size,
            )
            final_segments = DIARIZATION_ADAPTERS[args.diar_backend](
                audio_for_diar, asr_segments, params)
    else:
        final_segments = asr_segments

    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"  Results ({len(final_segments)} segments, {elapsed:.1f}s processing)")
    print(f"{'='*60}\n")

    if args.output:
        ext = Path(args.output).suffix.lower()
        if ext == ".json":
            output_json(final_segments, args.output)
        elif ext == ".srt":
            output_srt(final_segments, args.output)
        elif ext == ".vtt":
            output_vtt(final_segments, args.output)
        elif ext == ".dialogue" or ext == ".dialog":
            output_dialogue(final_segments, args.output)
        else:
            output_text(final_segments, args.output)
    else:
        output_text(final_segments)

    if audio_for_asr != args.audio and Path(audio_for_asr).exists():
        os.remove(audio_for_asr)

    if video_extracted and args.audio != original_input and Path(args.audio).exists():
        os.remove(args.audio)

    return final_segments


if __name__ == "__main__":
    main()
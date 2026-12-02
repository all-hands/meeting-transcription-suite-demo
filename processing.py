import datetime
import gc
import io
import os
import shlex
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from engine_bridge import ENGINE_DIR
import engine_bridge

engine_bridge.ensure_path()
import audio_filters as _filters
from model_catalog import (BACKEND_MODEL_FLAGS, CLI_BACKEND_FW,
                           CLI_FLAG_BACKEND, CLI_FLAG_CLUST_THRESH,
                           CLI_FLAG_COMPRESS, CLI_FLAG_COMPRESS_RATIO,
                           CLI_FLAG_COMPRESS_THR, CLI_FLAG_DIAR_BACKEND,
                           CLI_FLAG_DIAR_MODEL, CLI_FLAG_ESTIMATE,
                           CLI_FLAG_COMPRESS_ATTACK, CLI_FLAG_COMPRESS_RELEASE,
                           CLI_FLAG_GATE_HOLD, CLI_FLAG_GATE_REDUCTION,
                           CLI_FLAG_GATE_THRESH, CLI_FLAG_NR_PROFILE,
                           CLI_FLAG_NR_STRENGTH,
                           CLI_FLAG_HP_CUTOFF, CLI_FLAG_LANGUAGE,
                           CLI_FLAG_MAX_DURATION, CLI_FLAG_MAX_SPEAKERS,
                           CLI_FLAG_MIN_CLUSTER, CLI_FLAG_MIN_SPEAKERS,
                           CLI_FLAG_NO_DIARIZE, CLI_FLAG_NO_HIGHPASS,
                           CLI_FLAG_NO_NORMALIZE, CLI_FLAG_NOISE_GATE,
                           CLI_FLAG_NOISE_REDUCE, CLI_FLAG_NUM_SPEAKERS,
                           CLI_FLAG_OUTPUT, CLI_FLAG_TARGET_DB,
                           CLI_FLAG_VAD_MIN_OFF, CLI_FLAG_VAD_MIN_ON,
                           DIAR_BACKEND_WHISPERX, DIAR_MODEL_DEFAULTS,
                           TIMESTAMP_FMT, default_model_for)


def free_model_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except ImportError:
        pass


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(src_rate, dst_rate)
    return resample_poly(audio, dst_rate // g, src_rate // g).astype(np.float32)

ASR_SAMPLE_RATE = 16000


STEP_HP = "highpass"
STEP_NORM = "normalize"
STEP_COMP = "compress"
STEP_GATE = "noise_gate"
STEP_NR = "noise_reduce"

AXIS_CUTOFF_HZ = "cutoff_hz"
AXIS_TARGET_DB = "target_db"
AXIS_THRESHOLD_DB = "threshold_db"
AXIS_RATIO = "ratio"
AXIS_ATTACK_MS = "attack_ms"
AXIS_RELEASE_MS = "release_ms"
AXIS_HOLD_MS = "hold_ms"
AXIS_NOISE_PROFILE_SEC = "noise_profile_sec"
AXIS_PROP_DECREASE = "prop_decrease"
AXIS_REDUCTION_DB = "reduction_db"

STEP_DEFAULTS: dict[str, dict] = {
    STEP_HP:   {AXIS_CUTOFF_HZ: _filters.DEFAULT_HP_CUTOFF_HZ},
    STEP_NORM: {AXIS_TARGET_DB: _filters.DEFAULT_TARGET_DB},
    STEP_COMP: {AXIS_THRESHOLD_DB: _filters.DEFAULT_COMP_THRESHOLD_DB,
                AXIS_RATIO: _filters.DEFAULT_COMP_RATIO,
                AXIS_ATTACK_MS: _filters.DEFAULT_COMP_ATTACK_MS,
                AXIS_RELEASE_MS: _filters.DEFAULT_COMP_RELEASE_MS},
    STEP_GATE: {AXIS_THRESHOLD_DB: _filters.DEFAULT_GATE_THRESHOLD_DB,
                AXIS_HOLD_MS: _filters.DEFAULT_GATE_HOLD_MS,
                AXIS_REDUCTION_DB: _filters.DEFAULT_GATE_REDUCTION_DB},
    STEP_NR:   {AXIS_NOISE_PROFILE_SEC: _filters.DEFAULT_NR_PROFILE_SEC,
                AXIS_PROP_DECREASE: _filters.DEFAULT_NR_PROP_DECREASE},
}

STEP_CLI_AXES: dict[str, tuple[str | None, str | None, tuple[tuple[str, str], ...]]] = {
    STEP_HP:   (None, CLI_FLAG_NO_HIGHPASS,
                ((AXIS_CUTOFF_HZ, CLI_FLAG_HP_CUTOFF),)),
    STEP_NORM: (None, CLI_FLAG_NO_NORMALIZE,
                ((AXIS_TARGET_DB, CLI_FLAG_TARGET_DB),)),
    STEP_COMP: (CLI_FLAG_COMPRESS, None,
                ((AXIS_RATIO, CLI_FLAG_COMPRESS_RATIO),
                 (AXIS_THRESHOLD_DB, CLI_FLAG_COMPRESS_THR),
                 (AXIS_ATTACK_MS, CLI_FLAG_COMPRESS_ATTACK),
                 (AXIS_RELEASE_MS, CLI_FLAG_COMPRESS_RELEASE))),
    STEP_GATE: (CLI_FLAG_NOISE_GATE, None,
                ((AXIS_THRESHOLD_DB, CLI_FLAG_GATE_THRESH),
                 (AXIS_HOLD_MS, CLI_FLAG_GATE_HOLD),
                 (AXIS_REDUCTION_DB, CLI_FLAG_GATE_REDUCTION))),
    STEP_NR:   (CLI_FLAG_NOISE_REDUCE, None,
                ((AXIS_PROP_DECREASE, CLI_FLAG_NR_STRENGTH),
                 (AXIS_NOISE_PROFILE_SEC, CLI_FLAG_NR_PROFILE))),
}

CLI_AXIS_FORMAT = {AXIS_CUTOFF_HZ: lambda v: str(int(round(v)))}

DB_EPS = 1e-10


def db_to_linear(db: float) -> float:
    return float(10 ** (db / 20.0))


def linear_to_db(lin):
    return 20 * np.log10(lin)


def highpass_filter(
    audio: np.ndarray,
    sr: int,
    cutoff_hz: float = STEP_DEFAULTS[STEP_HP][AXIS_CUTOFF_HZ],
    order: int = 2,
) -> np.ndarray:
    return _filters.highpass_filter(audio, sr, cutoff_hz=cutoff_hz, order=order)


def normalize_audio(
    audio: np.ndarray,
    sr: int,
    target_db: float = STEP_DEFAULTS[STEP_NORM][AXIS_TARGET_DB],
) -> np.ndarray:
    return _filters.normalize_audio(audio, sr, target_db=target_db)


def compress_audio(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = STEP_DEFAULTS[STEP_COMP][AXIS_THRESHOLD_DB],
    ratio: float = STEP_DEFAULTS[STEP_COMP][AXIS_RATIO],
    attack_ms: float = STEP_DEFAULTS[STEP_COMP][AXIS_ATTACK_MS],
    release_ms: float = STEP_DEFAULTS[STEP_COMP][AXIS_RELEASE_MS],
) -> np.ndarray:
    return _filters.compress_audio(
        audio, sr, threshold_db=threshold_db, ratio=ratio,
        attack_ms=attack_ms, release_ms=release_ms)


def noise_gate(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = STEP_DEFAULTS[STEP_GATE][AXIS_THRESHOLD_DB],
    hold_ms: float = STEP_DEFAULTS[STEP_GATE][AXIS_HOLD_MS],
    reduction_db: float = STEP_DEFAULTS[STEP_GATE][AXIS_REDUCTION_DB],
) -> np.ndarray:
    threshold_db = _filters.speech_safe_gate_threshold(audio, sr, threshold_db)
    return _filters.noise_gate(
        audio, sr, threshold_db=threshold_db, hold_ms=hold_ms,
        reduction_db=reduction_db)

NOISEREDUCE_PIP_INSTALL = "pip install noisereduce"


def reduce_noise_audio(
    audio: np.ndarray,
    sr: int,
    noise_profile_sec: float = STEP_DEFAULTS[STEP_NR][AXIS_NOISE_PROFILE_SEC],
    prop_decrease: float = STEP_DEFAULTS[STEP_NR][AXIS_PROP_DECREASE],
) -> np.ndarray:
    """
    Stationary noise reduction via noisereduce; profiles the noise floor
    from the first noise_profile_sec seconds (must be room tone before
    anyone speaks). prop_decrease=0.85 removes 85%; lower it if you hear
    watery artifacts. Requires: {NOISEREDUCE_PIP_INSTALL}
    Canonical math: audio_filters.reduce_noise_audio (which raises the
    ImportError re-labelled below so the pip hint stays this module's).
    """
    try:
        return _filters.reduce_noise_audio(
            audio, sr, noise_profile_sec=noise_profile_sec,
            prop_decrease=prop_decrease)
    except ImportError as exc:
        raise ImportError(
            f"noisereduce is required for the noise_reduce step — "
            f"{NOISEREDUCE_PIP_INSTALL}"
        ) from exc


STEP_FN: dict = {
    STEP_HP:   highpass_filter,
    STEP_NORM: normalize_audio,
    STEP_COMP: compress_audio,
    STEP_GATE: noise_gate,
    STEP_NR:   reduce_noise_audio,
}

STEP_LABEL: dict = {
    STEP_HP:   "HP",
    STEP_NORM: "Norm",
    STEP_COMP: "Comp",
    STEP_GATE: "Gate",
    STEP_NR:   "NR",
}

PRESETS: OrderedDict = OrderedDict([
    ("① Original",                                  []),
    ("② High-pass filter",                          [STEP_HP]),
    ("③ Normalize",                                 [STEP_NORM]),
    ("④ Dynamic compression",                       [STEP_COMP]),
    ("⑤ Noise gate only ⚠ normalize first!",          [STEP_GATE]),
    ("⑥ Noise reduction only ⚠ normalize first!",   [STEP_NR]),
    ("⑦ HP → Normalize",                            [STEP_HP, STEP_NORM]),
    ("⑧ HP → Norm → Compress",                      [STEP_HP, STEP_NORM, STEP_COMP]),
    ("⑨ HP → Norm → Gate",                          [STEP_HP, STEP_NORM, STEP_GATE]),
    ("⑩ HP → Norm → Noise reduce",                  [STEP_HP, STEP_NORM, STEP_NR]),
    ("⑪ HP → Norm → Noise reduce → Compress",       [STEP_HP, STEP_NORM, STEP_NR, STEP_COMP]),
    ("⑫ Full (HP → Norm → Gate → NR → Compress)",   [STEP_HP, STEP_NORM, STEP_GATE, STEP_NR, STEP_COMP]),
])

PRESET_COUNT = len(PRESETS)


def preset_for_steps(steps: list[str]) -> str:
    return next(n for n, s in PRESETS.items() if s == steps)


def file_probe(path: str) -> tuple[float, int, int]:
    with sf.SoundFile(path) as f:
        return len(f) / f.samplerate, f.samplerate, f.channels


def load_sample(path: str, start_sec: float, duration_sec: float) -> tuple[np.ndarray, int]:
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        channels = f.channels
        total_frames = len(f)
        start_frame = min(int(start_sec * sr), max(0, total_frames - 1))
        n_frames = min(int(duration_sec * sr), total_frames - start_frame)
        f.seek(start_frame)
        audio = f.read(n_frames, dtype="float32", always_2d=True)
    return (audio.mean(axis=1) if channels > 1 else audio[:, 0]), sr


def load_noise_prefix(path: str, duration_sec: float) -> np.ndarray:
    audio, _ = load_sample(path, 0.0, duration_sec + 0.1)
    return audio

def load_bench_sample(
    path: str, start_sec: float, duration_sec: float, nr_profile_sec: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    audio, sr = load_sample(path, start_sec, duration_sec)
    noise_prefix = load_noise_prefix(path, nr_profile_sec)
    return audio, noise_prefix, sr


def _apply_chain(
    audio: np.ndarray,
    sr: int,
    steps: list[str],
    params: dict,
) -> np.ndarray:
    for step in steps:
        audio = STEP_FN[step](audio, sr, **params.get(step, {}))
    return audio


def apply_chain_with_noise_prefix(
    audio_raw: np.ndarray,
    noise_prefix: np.ndarray,
    sr: int,
    steps: list[str],
    params: dict,
) -> np.ndarray:
    if STEP_NR not in steps:
        return _apply_chain(audio_raw.copy(), sr, steps, params)

    combined = np.concatenate([noise_prefix, audio_raw])
    processed = _apply_chain(combined.copy(), sr, steps, params)
    return processed[-len(audio_raw):]


def to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    audio = np.clip(audio, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype=WAV_SUBTYPE)
    buf.seek(0)
    return buf.read()


def compute_rms_envelope(path: str, target_points: int = 4000) -> tuple:
    with sf.SoundFile(path) as f:
        total_frames = len(f)
        sr = f.samplerate
        total_duration = total_frames / sr
        block_size = max(256, total_frames // target_points)

    rms_values: list[float] = []
    times_list: list[float] = []
    frame_pos = 0

    for block in sf.blocks(path, blocksize=block_size, dtype="float32", always_2d=True):
        mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
        rms_values.append(float(np.sqrt(np.mean(mono ** 2) + 1e-12)))
        times_list.append(frame_pos / sr)
        frame_pos += len(block)

    return np.array(times_list), np.array(rms_values), int(sr), float(total_duration)


TRANSCRIBE_CLI = ENGINE_DIR / "transcribe_meeting.py"


def run_cli(cmd_list: list[str], env_extra: dict[str, str] | None = None,
            *, status: dict | None = None):
    proc = None
    try:
        proc = subprocess.Popen(
            cmd_list,
            env={**os.environ, **env_extra} if env_extra else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            yield line
        proc.wait()
        if status is not None:
            status["returncode"] = proc.returncode
        if proc.returncode == 0:
            yield "\n✅  Done — exit code 0.\n"
        else:
            yield f"\n❌  Process exited with code {proc.returncode}\n"
    except FileNotFoundError as exc:
        yield f"❌  Command not found: {exc}\n"
    except Exception as exc:
        yield f"❌  Error: {exc}\n"
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def run_accepted(status: dict, output_path: str | Path) -> bool:
    return status.get("returncode") == 0 and Path(output_path).exists()


WAV_SUBTYPE = "PCM_16"


CLUST_THRESHOLD_DEFAULT = 0.7
MIN_CLUSTER_SIZE_DEFAULT = 15


ENV_HF_TOKEN = "HF_TOKEN"
TSPEC_KEY_BACKEND = "backend"
TSPEC_KEY_VAD_MIN_DUR_ON = "vad_min_dur_on"
TSPEC_KEY_VAD_MIN_DUR_OFF = "vad_min_dur_off"

@dataclass
class TranscribeSpec:
    audio_path: str
    steps: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    backend: str = CLI_BACKEND_FW
    backend_model: str | None = None
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    language: str | None = None
    output_path: str | None = None
    hf_token: str = ""
    no_diarize: bool = False
    estimate: bool = False
    diar_backend: str = DIAR_BACKEND_WHISPERX
    diar_model: str = DIAR_MODEL_DEFAULTS[DIAR_BACKEND_WHISPERX]
    vad_min_dur_on: float = 0.0
    vad_min_dur_off: float = 0.0
    clust_threshold: float | None = None
    min_cluster_size: int | None = None
    max_duration: float | None = None

    def _axis_value(self, step: str, axis: str):
        return self.params.get(step, {}).get(axis, STEP_DEFAULTS[step][axis])

    def output_stem(self, now: datetime.datetime | None = None) -> str:
        now = now or datetime.datetime.now()
        stem = Path(self.audio_path).stem
        now_str = now.strftime(TIMESTAMP_FMT)
        model = self.backend_model or default_model_for(self.backend)
        if model:
            backend_str = f"backend-{self.backend}-{Path(model).name}"
        else:
            backend_str = f"backend-{self.backend}"

        pre_parts = []
        if STEP_HP in self.steps:
            pre_parts.append(f"highpass-{int(self._axis_value(STEP_HP, AXIS_CUTOFF_HZ))}Hz")
        if STEP_GATE in self.steps:
            pre_parts.append(f"noise-gate-{int(self._axis_value(STEP_GATE, AXIS_THRESHOLD_DB))}dB")
        if STEP_NR in self.steps:
            pre_parts.append("noise-reduce")
        if STEP_COMP in self.steps:
            pre_parts.append(f"compress-{int(self._axis_value(STEP_COMP, AXIS_THRESHOLD_DB))}dB")
        if STEP_NORM in self.steps:
            pre_parts.append(f"normalize-{int(self._axis_value(STEP_NORM, AXIS_TARGET_DB))}dB")
        pre_str = "_".join(pre_parts) if pre_parts else "no-preprocessing"

        if self.no_diarize or not self.hf_token:
            diar_str = "no-diarization"
        else:
            diar_str = f"diarize-{self.diar_backend}"
            if self.num_speakers:
                diar_str += f"-exact-{self.num_speakers}-spk"
            elif self.min_speakers or self.max_speakers:
                diar_str += (
                    f"-range-{self.min_speakers or 'any'}-"
                    f"to-{self.max_speakers or 'any'}-spk"
                )
            else:
                diar_str += "-auto-spk"

        return f"{stem}_{now_str}_{backend_str}_{pre_str}_{diar_str}"

    def to_argv(self) -> list[str]:
        parts = [sys.executable, "-u", str(TRANSCRIBE_CLI), self.audio_path,
                 CLI_FLAG_BACKEND, self.backend]

        flag, default_model = BACKEND_MODEL_FLAGS.get(self.backend, (None, None))
        if flag and self.backend_model and self.backend_model != default_model:
            parts += [flag, self.backend_model]

        if self.num_speakers:
            parts += [CLI_FLAG_NUM_SPEAKERS, str(self.num_speakers)]
        else:
            if self.min_speakers:
                parts += [CLI_FLAG_MIN_SPEAKERS, str(self.min_speakers)]
            if self.max_speakers:
                parts += [CLI_FLAG_MAX_SPEAKERS, str(self.max_speakers)]

        if self.language:
            parts += [CLI_FLAG_LANGUAGE, self.language]

        if self.max_duration is not None and self.max_duration > 0:
            parts += [CLI_FLAG_MAX_DURATION, str(self.max_duration)]

        if self.no_diarize:
            parts.append(CLI_FLAG_NO_DIARIZE)
        elif self.hf_token:
            parts += [CLI_FLAG_DIAR_BACKEND, self.diar_backend,
                      CLI_FLAG_DIAR_MODEL, self.diar_model]
            if self.vad_min_dur_on > 0:
                parts += [CLI_FLAG_VAD_MIN_ON, str(self.vad_min_dur_on)]
            if self.vad_min_dur_off > 0:
                parts += [CLI_FLAG_VAD_MIN_OFF, str(self.vad_min_dur_off)]
            if self.clust_threshold is not None:
                parts += [CLI_FLAG_CLUST_THRESH, str(self.clust_threshold)]
            if self.min_cluster_size is not None:
                parts += [CLI_FLAG_MIN_CLUSTER, str(self.min_cluster_size)]

        for step, (on_flag, off_flag, axes) in STEP_CLI_AXES.items():
            if step not in self.steps:
                if off_flag is not None:
                    parts.append(off_flag)
                continue
            if on_flag is not None:
                parts.append(on_flag)
            for axis, flag in axes:
                value = self._axis_value(step, axis)
                if value is None or value == STEP_DEFAULTS[step][axis]:
                    continue
                parts += [flag, CLI_AXIS_FORMAT.get(axis, str)(value)]

        if self.output_path:
            parts += [CLI_FLAG_OUTPUT, self.output_path]

        if self.estimate:
            parts.append(CLI_FLAG_ESTIMATE)

        return parts

    def child_env(self) -> dict[str, str]:
        if self.hf_token and not self.no_diarize:
            return {ENV_HF_TOKEN: self.hf_token}
        return {}

    def to_display(self) -> str:
        def is_flag(tok: str) -> bool:
            return tok.startswith("-") and not (
                len(tok) > 1 and (tok[1].isdigit() or tok[1] == "."))

        argv = self.to_argv()
        lines: list[str] = []
        i = 0
        while i < len(argv):
            group = [argv[i]]
            if (is_flag(argv[i]) and i + 1 < len(argv) and not is_flag(argv[i + 1])):
                group.append(argv[i + 1])
                i += 1
            lines.append(" ".join(shlex.quote(t) for t in group))
            i += 1
        shown = " \\\n  ".join(lines)
        if self.child_env():
            shown = f"{ENV_HF_TOKEN}=<your token> \\\n  {shown}"
        return shown


# WARNING: the reduce_noise_audio docstring above has a {placeholder} that is
# filled in here. Keep that docstring: without it this line raises at import.
# (An f-string cannot be a docstring: CPython leaves it unevaluated, so __doc__
# is None.)
reduce_noise_audio.__doc__ = reduce_noise_audio.__doc__.format(
    NOISEREDUCE_PIP_INSTALL=NOISEREDUCE_PIP_INSTALL)

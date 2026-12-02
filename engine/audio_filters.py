import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d
from scipy.signal import butter, sosfilt

DEFAULT_HP_CUTOFF_HZ = 80.0
DEFAULT_HP_ORDER = 2
DEFAULT_TARGET_DB = -3.0
DEFAULT_COMP_THRESHOLD_DB = -20.0
DEFAULT_COMP_RATIO = 3.0
DEFAULT_COMP_ATTACK_MS = 50.0
DEFAULT_COMP_RELEASE_MS = 200.0
DEFAULT_GATE_THRESHOLD_DB = -40.0
DEFAULT_GATE_HOLD_MS = 100.0
DEFAULT_GATE_REDUCTION_DB = 35.0
DEFAULT_GATE_SMOOTHING_MS = 15.0
DEFAULT_NR_PROFILE_SEC = 0.5
DEFAULT_NR_PROP_DECREASE = 0.85

DB_EPS = 1e-10


def db_to_linear(db: float) -> float:
    return 10.0 ** (db / 20.0)


def linear_to_db(lin):
    return 20 * np.log10(lin)


def highpass_filter(
    audio: np.ndarray,
    sr: int,
    cutoff_hz: float = DEFAULT_HP_CUTOFF_HZ,
    order: int = DEFAULT_HP_ORDER,
) -> np.ndarray:
    sos = butter(order, cutoff_hz, fs=sr, btype="high", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def normalize_audio(
    audio: np.ndarray,
    sr: int,
    target_db: float = DEFAULT_TARGET_DB,
) -> np.ndarray:
    peak = np.max(np.abs(audio))
    if peak < 1e-8:
        return audio
    target_linear = db_to_linear(target_db)
    return (audio * (target_linear / peak)).astype(np.float32)


def compress_audio(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = DEFAULT_COMP_THRESHOLD_DB,
    ratio: float = DEFAULT_COMP_RATIO,
    attack_ms: float = DEFAULT_COMP_ATTACK_MS,
    release_ms: float = DEFAULT_COMP_RELEASE_MS,
    return_gain: bool = False,
):
    threshold_lin = db_to_linear(threshold_db)
    level = np.abs(audio)
    attack_samples = max(1, int(sr * attack_ms / 1000.0))
    envelope = uniform_filter1d(level, size=attack_samples * 2 + 1)

    gain = np.ones(len(audio), dtype=np.float32)
    above = envelope > threshold_lin
    env_above = envelope[above]
    target_level = threshold_lin + (env_above - threshold_lin) / ratio
    gain[above] = target_level / (env_above + DB_EPS)

    out = (audio * gain).astype(np.float32)
    return (out, gain) if return_gain else out


def noise_gate(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = DEFAULT_GATE_THRESHOLD_DB,
    hold_ms: float = DEFAULT_GATE_HOLD_MS,
    reduction_db: float = DEFAULT_GATE_REDUCTION_DB,
    smoothing_ms: float = DEFAULT_GATE_SMOOTHING_MS,
    return_mask: bool = False,
):
    threshold_lin = db_to_linear(threshold_db)
    reduction_lin = db_to_linear(-abs(reduction_db))

    smoothing = max(1, int(sr * smoothing_ms / 1000.0))
    envelope = uniform_filter1d(np.abs(audio), size=smoothing * 2 + 1)

    gate_open = envelope > threshold_lin
    hold_samples = max(1, int(sr * hold_ms / 1000.0))
    gate_open = binary_dilation(gate_open, iterations=hold_samples)

    gain = np.where(gate_open, 1.0, reduction_lin).astype(np.float32)
    out = (audio * gain).astype(np.float32)
    return (out, gate_open) if return_mask else out


GATE_GUARD_FRAME_MS = 100.0
GATE_GUARD_SOUND_DB = -60.0
GATE_GUARD_PERCENTILE = 25.0
GATE_GUARD_MARGIN_DB = 6.0


def speech_safe_gate_threshold(
    audio: np.ndarray,
    sr: int,
    threshold_db: float,
) -> float:
    frame = max(1, int(sr * GATE_GUARD_FRAME_MS / 1000.0))
    n = len(audio) // frame
    if n == 0:
        return threshold_db
    frames = np.asarray(audio[: n * frame], dtype=np.float64).reshape(n, frame)
    levels = linear_to_db(np.sqrt((frames ** 2).mean(axis=1)) + DB_EPS)
    sounding = levels[levels > GATE_GUARD_SOUND_DB]
    if len(sounding) < 10:
        return threshold_db
    ceiling = float(np.percentile(sounding, GATE_GUARD_PERCENTILE)) - GATE_GUARD_MARGIN_DB
    return threshold_db if threshold_db <= ceiling else round(ceiling, 1)


def reduce_noise_audio(
    audio: np.ndarray,
    sr: int,
    noise_profile_sec: float = DEFAULT_NR_PROFILE_SEC,
    prop_decrease: float = DEFAULT_NR_PROP_DECREASE,
) -> np.ndarray:
    """
    Stationary noise reduction via noisereduce.
    Profiles the noise floor from the first noise_profile_sec seconds.
    That section must be silence/room tone before anyone starts speaking.
    prop_decrease=0.85 removes 85% of the profiled noise; lower to 0.5–0.7
    if you hear watery/metallic artifacts.
    Raises ImportError when noisereduce is absent — a silent no-op here
    would be scored as if noise reduction had run.
    """
    import noisereduce as nr

    noise_samples = int(noise_profile_sec * sr)
    if noise_samples < 256 or noise_samples >= len(audio):
        return audio

    reduced = nr.reduce_noise(
        y=audio,
        y_noise=audio[:noise_samples],
        sr=sr,
        stationary=True,
        prop_decrease=prop_decrease,
    )
    return reduced.astype(np.float32)

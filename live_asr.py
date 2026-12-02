from __future__ import annotations

import importlib.util
import queue
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import numpy as np

from format_converter import Segment as LiveSegment
from audio_quality import CLIP_SAMPLE_THRESHOLD
from display_formats import exc_str
from processing import (
    ASR_SAMPLE_RATE,
    db_to_linear,
    free_model_memory,
    resample_audio,
)
from live_backends import (DEFAULT_LANGUAGE, LIVE_BACKEND_FW, _imports_ok,
                           adapter_for)
from model_catalog import (DIAR_BACKEND_PYANNOTE, FW_BEAM_SIZE,
                           TS_MODEL_DEFAULT, default_diar_model)
from live_windows import (
    ATTR_ACTUAL_DEVICE_ID, ATTR_CLIP_COUNT, ATTR_ERROR_COUNT, ATTR_FELLBACK,
    ATTR_LAST_ERROR, ATTR_OVERFLOW_COUNT, ATTR_PAUSED, ATTR_STREAM,
    ATTR_UNDERFLOW_COUNT,
    DEDUP_TOLERANCE_S, DEFAULT_CHUNK_OVERLAP_S, OVERLAP_FRACTION,
    commit_words, overlap_cap_s, transcribe_loop,
)
__all__ = [
    "check_sounddevice", "check_pyannote", "SOUNDDEVICE_OK", "PYANNOTE_OK",
    "SOUNDDEVICE_PIP_INSTALL", "SHARED_DEVICE_NAMES",
    "DEV_KEY_ID", "DEV_KEY_NAME", "DEV_KEY_CHANNELS", "DEV_KEY_SAMPLE_RATE",
    "DEV_KEY_HOSTAPI", "DEV_KEY_IS_SHARED", "DEV_KEY_IS_RAW_HW",
    "get_input_devices", "device_by_id", "device_name", "find_shared_fallback_device",
    "pick_capture_rate", "apply_gain", "device_unavailable", "capture_channel_cap",
    "open_capture_with_fallback", "record_test_sample",
    "TEST_SAMPLE_DURATION_S", "CHANNEL_CAP", "DEFAULT_MIC_GAIN_DB",
    "MIC_SILENT_RMS", "MIC_SILENT_PEAK", "VU_FULL_SCALE",
    "DEFAULT_CHUNK_DURATION", "MIN_CHUNK_DURATION", "DEFAULT_VAD_MIN_SILENCE_MS",
    "DEFAULT_VAD_FILTER", "DEFAULT_BEAM_SIZE", "CLIP_MODES", "DEFAULT_CLIP_MODE",
    "LiveTranscriber", "run_post_hoc_diarization",
    "LiveSegment", "db_to_linear",
    "DEDUP_TOLERANCE_S", "DEFAULT_CHUNK_OVERLAP_S", "OVERLAP_FRACTION",
    "commit_words", "overlap_cap_s",
    "ATTR_ACTUAL_DEVICE_ID", "ATTR_CLIP_COUNT", "ATTR_ERROR_COUNT", "ATTR_FELLBACK",
    "ATTR_LAST_ERROR", "ATTR_OVERFLOW_COUNT", "ATTR_PAUSED", "ATTR_STREAM",
    "ATTR_UNDERFLOW_COUNT",
]

def check_sounddevice() -> bool:
    try:
        if importlib.util.find_spec("sounddevice") is None:
            return False
        importlib.import_module("sounddevice")
        return True
    except ImportError:
        return False
    except Exception:  # noqa: BLE001 - PortAudioError: no audio server/host
        return False


def check_pyannote() -> bool:
    return _imports_ok("pyannote.audio")


SOUNDDEVICE_OK = check_sounddevice()
PYANNOTE_OK = check_pyannote()


SOUNDDEVICE_PIP_INSTALL = "pip install sounddevice"


SHARED_DEVICE_NAMES = ("pipewire", "pulse", "default", "sysdefault")


DEV_KEY_ID         = "id"
DEV_KEY_NAME       = "name"
DEV_KEY_CHANNELS   = "channels"
DEV_KEY_SAMPLE_RATE = "sample_rate"
DEV_KEY_HOSTAPI    = "hostapi"
DEV_KEY_IS_SHARED  = "is_shared"
DEV_KEY_IS_RAW_HW  = "is_raw_hw"


def get_input_devices() -> list[dict]:
    if not SOUNDDEVICE_OK:
        return []
    import sounddevice as sd
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    inputs = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] <= 0:
            continue
        hostapi_name = (
            hostapis[d["hostapi"]]["name"] if d["hostapi"] < len(hostapis) else "?"
        )
        name_lower = d["name"].lower()
        is_shared = (
            d["name"] in SHARED_DEVICE_NAMES
            or any(s in name_lower for s in SHARED_DEVICE_NAMES)
        )
        is_raw_hw = name_lower.startswith("hw:") or ",dev=" in name_lower
        inputs.append({
            DEV_KEY_ID: i,
            DEV_KEY_NAME: d["name"],
            DEV_KEY_CHANNELS: d["max_input_channels"],
            DEV_KEY_SAMPLE_RATE: d["default_samplerate"],
            DEV_KEY_HOSTAPI: hostapi_name,
            DEV_KEY_IS_SHARED: is_shared,
            DEV_KEY_IS_RAW_HW: is_raw_hw,
        })
    inputs.sort(key=lambda d: (not d[DEV_KEY_IS_SHARED], d[DEV_KEY_IS_RAW_HW], d[DEV_KEY_ID]))
    return inputs


def device_by_id(devices: list[dict], device_id: int) -> Optional[dict]:
    return next((d for d in devices if d[DEV_KEY_ID] == device_id), None)


def device_name(devices: list[dict], device_id: int) -> str:
    d = device_by_id(devices, device_id)
    return d[DEV_KEY_NAME] if d else f"device {device_id}"


def find_shared_fallback_device() -> Optional[int]:
    if not SOUNDDEVICE_OK:
        return None
    import sounddevice as sd
    devices = sd.query_devices()
    for preferred in SHARED_DEVICE_NAMES:
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0 and d["name"].lower() == preferred:
                return i
    return next((d[DEV_KEY_ID] for d in get_input_devices() if d[DEV_KEY_IS_SHARED]), None)


def pick_capture_rate(device_id: int, preferred: int = ASR_SAMPLE_RATE) -> int:
    import sounddevice as sd
    try:
        sd.check_input_settings(device=device_id, samplerate=preferred, channels=1)
        return preferred
    except Exception:
        info = sd.query_devices(device_id)
        return int(info["default_samplerate"])


def apply_gain(audio: np.ndarray, gain_linear: float, clip_mode: str) -> np.ndarray:
    if gain_linear == 1.0:
        return audio
    audio = audio * gain_linear
    if clip_mode == CLIP_HARD:
        np.clip(audio, -1.0, 1.0, out=audio)
    elif clip_mode == CLIP_SOFT:
        np.tanh(audio, out=audio)
    return audio


TEST_SAMPLE_DURATION_S = 3.0
CHANNEL_CAP = 8
DEFAULT_MIC_GAIN_DB = 0.0
MIC_SILENT_RMS = 0.005
MIC_SILENT_PEAK = 0.01
VU_FULL_SCALE = 0.30


def device_unavailable(msg: str) -> bool:
    return "-9985" in msg or "unavailable" in msg.lower()


def capture_channel_cap(sd, device_id: int) -> int:
    info = sd.query_devices(device_id)
    return max(1, min(int(info.get("max_input_channels", 1)), CHANNEL_CAP))


def open_capture_with_fallback(
    open_fn: Callable[[int], Any],
    device_id: int,
    on_fallback: Optional[Callable[[int, int], None]] = None,
) -> tuple[Any, int, bool]:
    try:
        return open_fn(device_id), device_id, False
    except Exception as e:
        if not device_unavailable(str(e)):
            raise
        fb = find_shared_fallback_device()
        if fb is None or fb == device_id:
            raise
        if on_fallback is not None:
            on_fallback(device_id, fb)
        return open_fn(fb), fb, True

def record_test_sample(
    device_id: int,
    duration: float = TEST_SAMPLE_DURATION_S,
) -> tuple[np.ndarray, int, int]:
    import sounddevice as sd
    try:
        sd.stop()
    except Exception:
        pass

    def _record(dev_id: int) -> tuple[np.ndarray, int]:
        ch = capture_channel_cap(sd, dev_id)
        sr = pick_capture_rate(dev_id, preferred=ASR_SAMPLE_RATE)
        audio = sd.rec(
            int(duration * sr),
            samplerate=sr,
            channels=ch,
            device=dev_id,
            dtype="float32",
        )
        sd.wait()
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        return audio, sr

    (audio, sr), dev_used, _ = open_capture_with_fallback(_record, device_id)
    return audio, sr, dev_used


DEFAULT_CHUNK_DURATION = 4.0
MIN_CHUNK_DURATION = 2.0
DEFAULT_VAD_MIN_SILENCE_MS = 500
DEFAULT_VAD_FILTER = False
DEFAULT_BEAM_SIZE = FW_BEAM_SIZE
CLIP_MODES = ("hard", "soft", "off")
CLIP_HARD, CLIP_SOFT, CLIP_OFF = CLIP_MODES
DEFAULT_CLIP_MODE = CLIP_MODES[0]


class LiveTranscriber:
    TARGET_SAMPLE_RATE = ASR_SAMPLE_RATE

    def __init__(
        self,
        model_name: str = TS_MODEL_DEFAULT,
        backend: str = LIVE_BACKEND_FW,
        language: str = DEFAULT_LANGUAGE,
        device_id: Optional[int] = None,
        chunk_duration: float = DEFAULT_CHUNK_DURATION,
        vad_filter: bool = DEFAULT_VAD_FILTER,
        vad_min_silence_ms: int = DEFAULT_VAD_MIN_SILENCE_MS,
        beam_size: int = DEFAULT_BEAM_SIZE,
        clip_mode: str = DEFAULT_CLIP_MODE,
        input_channel: int = 0,
        save_chunks_dir: Optional[str] = None,
    ):
        self.model_name = model_name
        self.backend = backend
        self.language = language
        self.device_id = device_id
        self.chunk_duration = chunk_duration
        self.vad_filter = vad_filter
        self.vad_min_silence_ms = vad_min_silence_ms
        self.beam_size = beam_size
        self.clip_mode = clip_mode
        self.input_channel = input_channel
        self.save_chunks_dir = save_chunks_dir
        self._chunk_index = 0
        self._last_word: Optional[str] = None

        self.capture_sample_rate: int = self.TARGET_SAMPLE_RATE

        self.gain_linear: float = db_to_linear(DEFAULT_MIC_GAIN_DB)

        self.is_running = False
        self.start_time = 0.0
        self.is_paused = False
        self.paused_seconds = 0.0
        self._paused_at: Optional[float] = None
        self.audio_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.all_segments: list[LiveSegment] = []
        self.full_audio: list[np.ndarray] = []

        self.last_audio_level: float = 0.0
        self.recent_audio: deque = deque(maxlen=64)
        self._recent_lock = threading.Lock()
        setattr(self, ATTR_OVERFLOW_COUNT, 0)
        setattr(self, ATTR_UNDERFLOW_COUNT, 0)
        setattr(self, ATTR_CLIP_COUNT, 0)
        setattr(self, ATTR_ERROR_COUNT, 0)
        setattr(self, ATTR_LAST_ERROR, None)

        self.asr_model = None
        self.asr_processor = None
        self.asr_device = "cpu"

        self.transcribe_thread: Optional[threading.Thread] = None

    def _load_asr_model(self):
        adapter = adapter_for(self.backend)
        try:
            adapter.load(self)
        except Exception as e:
            raise RuntimeError(
                f"{adapter.label} backend failed to load: {exc_str(e)}") from e

    def _audio_callback(self, indata, frames, time_info, status):
        # INVARIANT: never `print` from here. Stdout writes hold the GIL and cause
        # input-overflow dropouts on the next callback. Track flags instead;
        # the main thread surfaces them later.
        if status:
            if status.input_overflow:
                setattr(self, ATTR_OVERFLOW_COUNT, getattr(self, ATTR_OVERFLOW_COUNT) + 1)
            if status.input_underflow:
                setattr(self, ATTR_UNDERFLOW_COUNT, getattr(self, ATTR_UNDERFLOW_COUNT) + 1)
        if indata.ndim > 1 and indata.shape[1] > 1:
            ch = max(0, min(self.input_channel, indata.shape[1] - 1))
            audio = indata[:, ch].copy()
        else:
            audio = indata.reshape(-1).copy()
        audio = apply_gain(audio, self.gain_linear, self.clip_mode)
        if float(np.max(np.abs(audio))) > CLIP_SAMPLE_THRESHOLD:
            setattr(self, ATTR_CLIP_COUNT, getattr(self, ATTR_CLIP_COUNT) + 1)
        self.audio_queue.put(audio)
        self.full_audio.append(audio)
        with self._recent_lock:
            self.recent_audio.append(audio)
        rms = float(np.sqrt(np.mean(audio * audio)))
        self.last_audio_level = 0.6 * self.last_audio_level + 0.4 * rms

    def _transcribe_loop(self):
        transcribe_loop(self)

    def start(self):
        import sounddevice as sd

        self.capture_sample_rate = pick_capture_rate(self.device_id, preferred=self.TARGET_SAMPLE_RATE)

        self._load_asr_model()

        self.is_running = True
        self.start_time = time.time()
        self.all_segments = []
        self.full_audio = []
        self.recent_audio.clear()
        self.last_audio_level = 0.0

        while not self.audio_queue.empty():
            self.audio_queue.get()
        while not self.result_queue.empty():
            self.result_queue.get()

        self.transcribe_thread = threading.Thread(target=self._transcribe_loop, daemon=True)
        self.transcribe_thread.start()

        try:
            stream, dev_id, fb = self._open_stream_with_fallback(sd)
            setattr(self, ATTR_STREAM, stream)
            setattr(self, ATTR_ACTUAL_DEVICE_ID, dev_id)
            setattr(self, ATTR_FELLBACK, fb)
            getattr(self, ATTR_STREAM).start()
        except Exception:
            self.is_running = False
            if self.transcribe_thread is not None:
                self.transcribe_thread.join(timeout=5.0)
                self.transcribe_thread = None
            raise

    def _open_stream_with_fallback(self, sd):
        try:
            sd.stop()
        except Exception:
            pass

        def _open(dev_id: int):
            sr = pick_capture_rate(dev_id, preferred=self.TARGET_SAMPLE_RATE)
            max_ch = capture_channel_cap(sd, dev_id)
            channels = max(1, min(self.input_channel + 1, max_ch))
            stream = sd.InputStream(
                device=dev_id,
                channels=channels,
                samplerate=sr,
                blocksize=0,
                callback=self._audio_callback,
            )
            return stream, sr

        def _on_fallback(wanted: int, fb: int):
            print(f"[live] Device {wanted} unavailable; falling back to shared device {fb}")

        (stream, sr), dev_id, fell_back = open_capture_with_fallback(
            _open, self.device_id, on_fallback=_on_fallback)
        self.capture_sample_rate = sr
        return stream, dev_id, fell_back

    def pause(self):
        if hasattr(self, ATTR_STREAM):
            try:
                stream = getattr(self, ATTR_STREAM)
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._paused_at = time.time()
        setattr(self, ATTR_PAUSED, True)

    def resume(self):
        import sounddevice as sd
        stream, dev_id, fb = self._open_stream_with_fallback(sd)
        setattr(self, ATTR_STREAM, stream)
        setattr(self, ATTR_ACTUAL_DEVICE_ID, dev_id)
        setattr(self, ATTR_FELLBACK, fb)
        getattr(self, ATTR_STREAM).start()
        if self._paused_at is not None:
            self.paused_seconds += time.time() - self._paused_at
        setattr(self, ATTR_PAUSED, False)

    def elapsed_seconds(self) -> float:
        now = self._paused_at if getattr(self, ATTR_PAUSED) else time.time()
        return max(0.0, now - self.start_time - self.paused_seconds)

    def stop(self) -> list[LiveSegment]:
        if hasattr(self, ATTR_STREAM):
            try:
                stream = getattr(self, ATTR_STREAM)
                stream.stop()
                stream.close()
            except Exception:
                pass
        self.is_running = False
        if self.transcribe_thread is not None:
            deadline = time.time() + 120.0
            while self.transcribe_thread.is_alive() and time.time() < deadline:
                self.transcribe_thread.join(timeout=1.0)
        return self.all_segments

    def shutdown(self) -> tuple[list[LiveSegment], np.ndarray, int]:
        segments = self.stop()
        full_audio = self.get_full_audio()
        wedged = (
            self.transcribe_thread is not None
            and self.transcribe_thread.is_alive()
        )
        if wedged:
            self.cleaned_up = False
        else:
            self.cleanup()
            self.cleaned_up = True
        return segments, full_audio, self.capture_sample_rate

    def get_new_segments(self) -> list[LiveSegment]:
        segments = []
        while not self.result_queue.empty():
            try:
                segments.append(self.result_queue.get_nowait())
            except queue.Empty:
                break
        return segments

    def get_full_audio(self) -> np.ndarray:
        if self.full_audio:
            return np.concatenate(self.full_audio)
        return np.array([])

    def get_recent_audio(self) -> np.ndarray:
        with self._recent_lock:
            chunks = list(self.recent_audio)
        if chunks:
            return np.concatenate(chunks)
        return np.array([])

    def cleanup(self):
        if self.asr_model is not None:
            try:
                self.asr_model.to("cpu")
            except Exception:
                pass
            del self.asr_model
            self.asr_model = None
        if self.asr_processor is not None:
            del self.asr_processor
            self.asr_processor = None
        free_model_memory()


def run_post_hoc_diarization(
    audio_capture: np.ndarray,
    capture_sr: int,
    segments: list["LiveSegment"],
    hf_token: str,
    num_speakers: Optional[int] = None,
) -> list["LiveSegment"]:
    if not PYANNOTE_OK or len(audio_capture) == 0 or not segments:
        return segments
    from pyannote.audio import Pipeline
    import torch

    diar_model = default_diar_model(DIAR_BACKEND_PYANNOTE)
    pipeline = Pipeline.from_pretrained(diar_model, token=hf_token or None)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {diar_model} — "
            "check that your HF token has accepted the model's license."
        )
    if torch.cuda.is_available():
        pipeline = pipeline.to(torch.device("cuda"))

    audio_16k = resample_audio(audio_capture, capture_sr, ASR_SAMPLE_RATE)
    waveform = torch.from_numpy(audio_16k).float().unsqueeze(0)
    diar_kwargs = {"waveform": waveform, "sample_rate": ASR_SAMPLE_RATE}
    pipe_kwargs = {}
    if num_speakers:
        pipe_kwargs["num_speakers"] = num_speakers
    diarization = pipeline(diar_kwargs, **pipe_kwargs)

    annotation = getattr(diarization, "speaker_diarization", diarization)
    turns = [(t.start, t.end, spk) for t, _, spk in annotation.itertracks(yield_label=True)]

    out: list[LiveSegment] = []
    for seg in segments:
        best_spk, best_overlap = None, 0.0
        for s, e, spk in turns:
            overlap = max(0.0, min(seg.end, e) - max(seg.start, s))
            if overlap > best_overlap:
                best_overlap, best_spk = overlap, spk
        out.append(LiveSegment(
            text=seg.text,
            start=seg.start,
            end=seg.end,
            speaker=best_spk,
        ))

    try:
        if hasattr(pipeline, "to"):
            pipeline.to(torch.device("cpu"))
    except Exception:
        pass
    del pipeline
    del waveform
    del diarization
    free_model_memory()

    return out


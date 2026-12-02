from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

import demo

from model_catalog import (FW_BEAM_SIZE, FW_CPU_COMPUTE_TYPE, FW_PKG_NAME,
                           OW_PKG_NAME, TS_MODEL_DEFAULT)
from processing import (ASR_SAMPLE_RATE, WAV_SUBTYPE, free_model_memory,
                        resample_audio)


_fw_models: dict[str, object] = {}
_fw_lock = threading.Lock()

def _fw_model(model_name: str) -> object:
    evicted = False
    with _fw_lock:
        model = _fw_models.get(model_name)
        if model is None:
            from faster_whisper import WhisperModel  # type: ignore
            evicted = bool(_fw_models)
            _fw_models.clear()
            model = WhisperModel(model_name, device="cpu", compute_type=FW_CPU_COMPUTE_TYPE)
            _fw_models[model_name] = model
    if evicted:
        free_model_memory()
    return model

def release_fw_models() -> None:
    with _fw_lock:
        _fw_models.clear()
    free_model_memory()

def _fw_transcribe(
    audio16: np.ndarray, model_name: str, language: str | None,
) -> tuple[list[tuple[float, float]], str]:
    model = _fw_model(model_name)
    segs, _info = model.transcribe(
        audio16, beam_size=FW_BEAM_SIZE, language=language, vad_filter=False
    )
    seg_list = list(segs)
    text = " ".join(s.text for s in seg_list).strip()
    return (
        [(s.avg_logprob, s.no_speech_prob) for s in seg_list],
        text,
    )


def _ow_transcribe(
    audio: np.ndarray, sr: int, model_name: str, language: str | None,
) -> tuple[list[tuple[float, float]], str]:
    import whisper  # type: ignore
    model = whisper.load_model(model_name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, np.clip(audio, -1.0, 1.0), sr, subtype=WAV_SUBTYPE)
            opts: dict = {"verbose": False}
            if language:
                opts["language"] = language
            result = model.transcribe(tmp_path, **opts)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        segs = result.get("segments", [])
        text = (result.get("text") or "").strip()
        return (
            [(s["avg_logprob"], s["no_speech_prob"]) for s in segs],
            text,
        )
    finally:
        del model
        free_model_memory()

NO_SPEECH_MARKER = "[no speech detected]"
TS_WORD_COUNT      = "word_count"
TS_AVG_CONFIDENCE  = "avg_confidence"
TS_NO_SPEECH_RATIO = "no_speech_ratio"
TS_TEXT_FULL       = "text_full"
TS_TEXT_PREVIEW    = "text_preview"
TS_SCORE           = "score"
TS_ENGINE          = "engine"

def _ts_result(stats: list[tuple[float, float]], text: str, engine: str) -> dict:
    words = len(text.split()) if text else 0
    if stats:
        avg_conf    = float(np.mean([np.exp(lp) for lp, _ns in stats]))
        no_sp_ratio = float(np.mean([ns for _lp, ns in stats]))
    else:
        avg_conf, no_sp_ratio = 0.0, 1.0
    return {
        TS_WORD_COUNT:      words,
        TS_AVG_CONFIDENCE:  round(avg_conf, 3),
        TS_NO_SPEECH_RATIO: round(no_sp_ratio, 3),
        TS_TEXT_FULL:       text or NO_SPEECH_MARKER,
        TS_TEXT_PREVIEW:    (text[:300] if text else NO_SPEECH_MARKER),
        TS_SCORE:           round(words * avg_conf * (1.0 - no_sp_ratio), 2),
        TS_ENGINE:          engine,
    }


SCORE_PARAM_MODEL_NAME = "model_name"

DEMO_NO_MODEL = ("The demo server runs no model; transcription scoring "
                 "works in a local install.")


def _refuse_in_demo() -> None:
    if demo.demo_mode():
        raise RuntimeError(DEMO_NO_MODEL)


def score_by_transcription(
    audio: np.ndarray,
    sr: int,
    language: str | None = None,
    model_name: str = TS_MODEL_DEFAULT,
) -> dict | None:
    """
    Score processed audio by actually transcribing it with Whisper.

    model_name: "tiny" (fastest), "base" (better confidence), "small" (best, slowest).

    Returns a dict with:
        word_count       – words recognised (more = gate/NR didn't kill speech)
        avg_confidence   – mean exp(avg_logprob) across segments ∈ [0, 1]
        no_speech_ratio  – fraction of segments Whisper thinks have no speech
        text_preview     – first 300 chars of recognised text
        score            – composite: word_count * avg_confidence * (1-no_speech)
        engine           – {FW_PKG_NAME} or {OW_PKG_NAME}

    Returns None if neither whisper package is installed; raises
    RuntimeError when a loaded engine fails — a crashed engine is a
    failure, not a 0.0-scored transcript.
    """
    _refuse_in_demo()
    audio16 = resample_audio(audio, sr, ASR_SAMPLE_RATE)
    try:
        stats, text = _fw_transcribe(audio16, model_name, language)
        return _ts_result(stats, text, FW_PKG_NAME)
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"{FW_PKG_NAME}: {exc}") from exc

    try:
        stats, text = _ow_transcribe(audio, sr, model_name, language)
        return _ts_result(stats, text, OW_PKG_NAME)
    except ImportError:
        return None
    except Exception as exc:
        raise RuntimeError(f"{OW_PKG_NAME}: {exc}") from exc


QUICK_PARAM_MODEL_NAME = "model_name"

def quick_transcribe(
    audio: np.ndarray,
    sr: int,
    model_name: str = TS_MODEL_DEFAULT,
    language: str | None = None,
) -> str | None:
    _refuse_in_demo()
    audio16 = resample_audio(audio, sr, ASR_SAMPLE_RATE)
    try:
        _stats, text = _fw_transcribe(audio16, model_name, language)
        return text
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"{FW_PKG_NAME}: {exc}") from exc

    try:
        _stats, text = _ow_transcribe(audio, sr, model_name, language)
        return text
    except ImportError:
        return None
    except Exception as exc:
        raise RuntimeError(f"{OW_PKG_NAME}: {exc}") from exc


# WARNING: the score_by_transcription docstring above has {placeholders} that are
# filled in here. Keep that docstring: without it this line raises at import.
# (An f-string cannot be a docstring: CPython leaves it unevaluated, so __doc__
# is None.)
score_by_transcription.__doc__ = score_by_transcription.__doc__.format(
    FW_PKG_NAME=FW_PKG_NAME, OW_PKG_NAME=OW_PKG_NAME)

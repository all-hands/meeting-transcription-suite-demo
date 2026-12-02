from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import platformdirs
import soundfile as sf

from model_catalog import (CANARY_1B_NC_MODEL, CANARY_FLASH_MODEL,
                           CANARY_FLASH_SHORT,
                           CLI_BACKEND_CANARY, CLI_BACKEND_CANARY_QWEN,
                           CLI_BACKEND_MOONSHINE, CLI_BACKEND_PARAKEET,
                           FW_CPU_COMPUTE_TYPE, FW_MODEL_SIZES,
                           FW_MODEL_TURBO, MOONSHINE_FAMILY_PREFIX,
                           MOONSHINE_TINY_MODEL, NEMO_PIP_INSTALL,
                           PARAKEET_LANGUAGES, PARAKEET_MODEL,
                           WHISPER_SIZE_BASE,
                           WHISPER_SIZE_MEDIUM, WHISPER_SIZE_SMALL,
                           WHISPER_SIZE_TINY, default_model_for,
                           short_model_name)

def _imports_ok(module: str) -> bool:
    try:
        head, *rest = module.split(".")
        spec = importlib.util.find_spec(head)
        for part in rest:
            if spec is None or spec.submodule_search_locations is None:
                return False
            spec = importlib.machinery.PathFinder.find_spec(
                part, list(spec.submodule_search_locations))
        return spec is not None
    except Exception:  # noqa: BLE001 - a broken finder/meta path reads absent
        return False


def check_faster_whisper() -> bool:
    return _imports_ok("faster_whisper")


def check_vosk() -> bool:
    return _imports_ok("vosk")


def check_nemo() -> bool:
    return _imports_ok("nemo.collections.asr")


def check_parakeet() -> bool:
    return _imports_ok("transformers.models.parakeet") and _imports_ok("librosa")


def check_moonshine() -> bool:
    return _imports_ok("transformers")


def check_qwen_asr() -> bool:
    return _imports_ok("qwen_asr")


FASTER_WHISPER_OK = check_faster_whisper()
VOSK_OK = check_vosk()
NEMO_OK = check_nemo()
PARAKEET_OK = check_parakeet()
MOONSHINE_OK = check_moonshine()
QWEN_ASR_OK = check_qwen_asr()

QWEN_LANG_MAP = {
    "en": "English",   "zh": "Chinese",  "yue": "Cantonese", "ar": "Arabic",
    "de": "German",    "fr": "French",   "es": "Spanish",    "pt": "Portuguese",
    "id": "Indonesian","it": "Italian",  "ko": "Korean",     "ru": "Russian",
    "th": "Thai",      "vi": "Vietnamese","ja": "Japanese",  "tr": "Turkish",
    "hi": "Hindi",     "ms": "Malay",    "nl": "Dutch",      "sv": "Swedish",
    "da": "Danish",    "fi": "Finnish",  "pl": "Polish",     "cs": "Czech",
    "fil": "Filipino", "fa": "Persian",  "el": "Greek",      "hu": "Hungarian",
    "mk": "Macedonian","ro": "Romanian",
}

LIVE_BACKEND_FW        = "faster-whisper"
LIVE_BACKEND_VOSK      = "vosk"
LIVE_BACKEND_NEMO      = "nemo"
LIVE_BACKEND_PARAKEET  = "parakeet"
LIVE_BACKEND_MOONSHINE = "moonshine"
LIVE_BACKEND_QWEN      = "qwen3-asr"

QWEN_LANGS_NOTE = "30+ langs"
QWEN_ASR_LABEL = "Qwen3-ASR"

QWEN_ASR_MODELS = ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B")
QWEN_ASR_FASTEST = QWEN_ASR_MODELS[0]
QWEN_ASR_BEST    = QWEN_ASR_MODELS[1]

LIVE_LANG_CODES = ("en", "de", "el", "es", "fr", "it", "ja", "ko", "nl", "pt", "ru", "zh")
assert all(c in QWEN_LANG_MAP for c in LIVE_LANG_CODES)
NEMO_CACHE_CLEAR = "rm -rf ~/.cache/torch/NeMo"

CANARY_QWEN_SHORT = short_model_name(default_model_for(CLI_BACKEND_CANARY_QWEN))
CANARY_QWEN_FAMILY = CANARY_QWEN_SHORT.rsplit("-", 1)[0]
CANARY_ALTS = " / ".join((
    short_model_name(default_model_for(CLI_BACKEND_CANARY)),
    CANARY_FLASH_SHORT,
    CLI_BACKEND_PARAKEET,
))

VOSK_CACHE_DIR = Path(platformdirs.user_cache_dir("vosk", appauthor=False))

GEN_MAX_NEW_TOKENS = 128

DEFAULT_LANGUAGE = "en"
LANG_AUTO = "auto"

VOSK_LANG_MAP = {DEFAULT_LANGUAGE: "en-us"}

ATTR_IS_SALM = "_is_salm"


def torch_device(cuda: bool) -> str:
    return "cuda" if cuda else "cpu"


class _FWBackend:
    available = FASTER_WHISPER_OK
    label = LIVE_BACKEND_FW
    missing_glyph = "❌"
    supports_vad = True
    supports_auto_language = True
    download_note = None

    def load(self, ctx):
        import torch
        from faster_whisper import WhisperModel
        cuda = torch.cuda.is_available()
        device = torch_device(cuda)
        compute_type = "float16" if cuda else FW_CPU_COMPUTE_TYPE
        ctx.asr_model = WhisperModel(ctx.model_name, device=device, compute_type=compute_type)

    def _transcribe_kwargs(self, ctx) -> dict:
        kw = dict(
            language=ctx.language if ctx.language != LANG_AUTO else None,
            beam_size=ctx.beam_size,
        )
        if ctx.vad_filter:
            kw["vad_filter"] = True
            kw["vad_parameters"] = {"min_silence_duration_ms": ctx.vad_min_silence_ms}
        return kw

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        segments, _ = ctx.asr_model.transcribe(audio_16k, **self._transcribe_kwargs(ctx))
        return " ".join(seg.text for seg in segments).strip()

    def transcribe_words(self, ctx, audio_16k: np.ndarray) -> list[tuple[float, float, str]]:
        segments, _ = ctx.asr_model.transcribe(
            audio_16k, word_timestamps=True, **self._transcribe_kwargs(ctx))
        words: list[tuple[float, float, str]] = []
        for seg in segments:
            for w in (seg.words or []):
                if w.word.strip():
                    words.append((w.start, w.end, w.word.strip()))
        return words

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        _FW_SIZE_NOTES = {
            WHISPER_SIZE_TINY:  "75M · fastest",
            WHISPER_SIZE_BASE:  "142M · fast",
            WHISPER_SIZE_SMALL: "466M · balanced",
            WHISPER_SIZE_MEDIUM: "1.5B · accurate",
            FW_MODEL_TURBO:     "best accuracy",
        }
        _FW_SIZE_NOTES.update(
            (size, f"{size} · whisper large-v3 class")
            for size in FW_MODEL_SIZES
            if size not in _FW_SIZE_NOTES
        )
        return [
            (LIVE_BACKEND_FW, size, f"{LIVE_BACKEND_FW} · {size}", note)
            for size in reversed(FW_MODEL_SIZES)
            if (note := _FW_SIZE_NOTES.get(size)) is not None
        ]


class _VoskBackend:
    available = VOSK_OK
    label = LIVE_BACKEND_VOSK
    missing_glyph = "⚪"
    supports_vad = False
    supports_auto_language = False
    download_note = f"Vosk uses pre-downloaded models from `{VOSK_CACHE_DIR}`."

    def load(self, ctx):
        import vosk
        lang = DEFAULT_LANGUAGE if ctx.language == LANG_AUTO else ctx.language
        vosk_lang = VOSK_LANG_MAP.get(lang, lang)
        model_path = VOSK_CACHE_DIR / f"vosk-model-small-{vosk_lang}"
        if not model_path.exists():
            raise RuntimeError(
                f"Vosk model not found at {model_path}. "
                f"Download from https://alphacephei.com/vosk/models"
            )
        vosk.SetLogLevel(-1)
        ctx.asr_model = vosk.Model(str(model_path))

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        import vosk
        rec = vosk.KaldiRecognizer(ctx.asr_model, ctx.TARGET_SAMPLE_RATE)
        rec.AcceptWaveform((np.clip(audio_16k, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
        result = json.loads(rec.FinalResult())
        return result.get("text", "").strip()

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        return [(LIVE_BACKEND_VOSK, "vosk", f"{LIVE_BACKEND_VOSK} · small", "lightweight streaming")]


class _NeMoBackend:
    available = NEMO_OK
    label = LIVE_BACKEND_NEMO
    missing_glyph = "⚪"
    supports_vad = False
    supports_auto_language = False
    download_note = "NeMo models download on first use (a few hundred MB to several GB)."

    def load(self, ctx):
        import torch
        cuda = torch.cuda.is_available()
        setattr(ctx, ATTR_IS_SALM, CANARY_QWEN_FAMILY in ctx.model_name.lower())
        if getattr(ctx, ATTR_IS_SALM):
            SALM = None
            for mod in ("nemo.collections.speechlm2.models",
                        "nemo.collections.speechlm.models"):
                try:
                    SALM = __import__(mod, fromlist=["SALM"]).SALM
                    break
                except (ImportError, AttributeError):
                    continue
            if SALM is None:
                raise RuntimeError(
                    f"{CANARY_QWEN_SHORT} needs NeMo's SpeechLM2 collection, which "
                    f"isn't available in this NeMo install. Either pick {CANARY_ALTS}, "
                    "or upgrade NeMo:\n"
                    f"    {NEMO_PIP_INSTALL}\n"
                    "If you also see a stale FileNotFoundError, delete the "
                    f"incomplete cache:  {NEMO_CACHE_CLEAR}/*/hf_hub_cache/nvidia/{CANARY_QWEN_FAMILY}-*"
                )
            try:
                ctx.asr_model = SALM.from_pretrained(ctx.model_name)
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"Loading {CANARY_QWEN_SHORT} failed (probably a corrupted/partial "
                    "NeMo cache from an earlier attempt). Clear it and retry:\n"
                    f"    {NEMO_CACHE_CLEAR}\n"
                    f"Original error: {e}"
                ) from e
        else:
            import nemo.collections.asr as nemo_asr
            try:
                ctx.asr_model = nemo_asr.models.ASRModel.from_pretrained(ctx.model_name)
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"Loading {ctx.model_name} failed (corrupted/partial cache). Clear it and retry:\n"
                    f"    {NEMO_CACHE_CLEAR}\n"
                    f"Original error: {e}"
                ) from e
        if cuda:
            if getattr(ctx, ATTR_IS_SALM):
                try:
                    ctx.asr_model = ctx.asr_model.to(device="cuda", dtype=torch.bfloat16)
                except Exception:
                    ctx.asr_model = ctx.asr_model.to("cuda")
                    try:
                        ctx.asr_model = ctx.asr_model.to(torch.bfloat16)
                    except Exception:
                        pass
            else:
                ctx.asr_model = ctx.asr_model.to("cuda")
        ctx.asr_model.eval()
        ctx.asr_device = torch_device(cuda)

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            sf.write(tmp, audio_16k, ctx.TARGET_SAMPLE_RATE)

            if getattr(ctx, ATTR_IS_SALM, False):
                import torch
                locator = getattr(ctx.asr_model, "audio_locator_tag", "<|audio|>")
                with torch.no_grad():
                    answer_ids = ctx.asr_model.generate(
                        prompts=[[{
                            "role": "user",
                            "content": f"Transcribe the following: {locator}",
                        }]],
                        audios=[tmp],
                        max_new_tokens=GEN_MAX_NEW_TOKENS,
                    )
                tok = ctx.asr_model.tokenizer
                ids_tensor = answer_ids[0].cpu()
                for fn_name in ("ids_to_text", "decode", "batch_decode"):
                    fn = getattr(tok, fn_name, None)
                    if fn is None:
                        continue
                    try:
                        arg = [ids_tensor.tolist()] if fn_name == "batch_decode" else ids_tensor
                        out = fn(arg)
                        text = out[0] if isinstance(out, (list, tuple)) else out
                        return (text or "").strip()
                    except Exception:
                        continue
                return ""

            hyps = ctx.asr_model.transcribe([tmp], batch_size=1, verbose=False)
        finally:
            Path(tmp).unlink(missing_ok=True)
        if not hyps:
            return ""
        h = hyps[0]
        if isinstance(h, list):
            h = h[0] if h else ""
        if hasattr(h, "text"):
            return (h.text or "").strip()
        return str(h).strip()

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        entries = []
        for mid, note in [
            (default_model_for(CLI_BACKEND_CANARY),     "multilingual, accurate"),
            (default_model_for(CLI_BACKEND_CANARY_QWEN), "top accuracy · slow per-chunk"),
            (CANARY_FLASH_MODEL, "multilingual, fast"),
            (CANARY_1B_NC_MODEL, "non-commercial use only (CC-BY-NC-4.0)"),
        ]:
            entries.append((LIVE_BACKEND_NEMO, mid, f"{LIVE_BACKEND_NEMO} · {short_model_name(mid)}", note))
        return entries


def _tokens_to_live_words(tokens: list[dict]) -> list[tuple[float, float, str]]:
    words: list[list] = []
    for t in tokens:
        tok = t["token"]
        if not words or tok.startswith(" "):
            words.append([float(t["start"]), float(t["end"]), tok])
        else:
            words[-1][1] = float(t["end"])
            words[-1][2] += tok
    return [(a, e, w.strip()) for a, e, w in words if w.strip()]


class _ParakeetBackend:
    available = PARAKEET_OK
    label = LIVE_BACKEND_PARAKEET
    missing_glyph = "⚪"
    supports_vad = False
    supports_auto_language = False
    download_note = (
        "Parakeet downloads ~2.4 GB on first use; on GPU it loads in bfloat16 "
        "(~2-3 GB VRAM). It detects the language itself, so the language pick is ignored."
    )

    def load(self, ctx):
        import torch
        from transformers import AutoProcessor, ParakeetForTDT
        cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if cuda else torch.float32
        ctx.asr_device = torch_device(cuda)
        ctx.asr_processor = AutoProcessor.from_pretrained(ctx.model_name)
        ctx.asr_model = (ParakeetForTDT.from_pretrained(ctx.model_name, dtype=dtype)
                         .to(ctx.asr_device).eval())

    def transcribe_words(self, ctx, audio_16k: np.ndarray) -> list[tuple[float, float, str]]:
        if len(audio_16k) == 0:
            return []
        import torch
        proc = ctx.asr_processor
        inputs = proc(audio_16k, sampling_rate=ctx.TARGET_SAMPLE_RATE,
                      return_tensors="pt").to(ctx.asr_device)
        inputs["input_features"] = inputs["input_features"].to(ctx.asr_model.dtype)
        with torch.inference_mode():
            out = ctx.asr_model.generate(**inputs, return_dict_in_generate=True)
        _, stamps = proc.decode(out.sequences[:1].cpu(), durations=out.durations[:1].cpu())
        return _tokens_to_live_words(stamps[0])

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        return " ".join(w for _, _, w in self.transcribe_words(ctx, audio_16k))

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        return [(LIVE_BACKEND_PARAKEET, PARAKEET_MODEL,
                 f"{LIVE_BACKEND_PARAKEET} · {short_model_name(PARAKEET_MODEL)}",
                 f"most accurate · {PARAKEET_LANGUAGES}")]


class _MoonshineBackend:
    available = MOONSHINE_OK
    label = LIVE_BACKEND_MOONSHINE
    missing_glyph = "⚪"
    supports_vad = False
    supports_auto_language = False
    download_note = "Moonshine downloads on first use (~80 MB / ~250 MB)."

    def load(self, ctx):
        import torch
        cuda = torch.cuda.is_available()
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        ctx.asr_processor = AutoProcessor.from_pretrained(ctx.model_name)
        ctx.asr_model = AutoModelForSpeechSeq2Seq.from_pretrained(ctx.model_name)
        ctx.asr_device = torch_device(cuda)
        ctx.asr_model = ctx.asr_model.to(ctx.asr_device)
        ctx.asr_model.eval()

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        import torch
        inputs = ctx.asr_processor(
            audio_16k, sampling_rate=ctx.TARGET_SAMPLE_RATE, return_tensors="pt"
        )
        inputs = {k: v.to(ctx.asr_device) for k, v in inputs.items()}
        with torch.no_grad():
            tokens = ctx.asr_model.generate(**inputs, max_new_tokens=GEN_MAX_NEW_TOKENS)
        return ctx.asr_processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        entries = []
        for mid, note in [
            (MOONSHINE_TINY_MODEL, "tiny multilingual"),
            (default_model_for(CLI_BACKEND_MOONSHINE),      "small multilingual"),
        ]:
            short = short_model_name(mid, strip_prefix=MOONSHINE_FAMILY_PREFIX)
            entries.append((LIVE_BACKEND_MOONSHINE, mid, f"{LIVE_BACKEND_MOONSHINE} · {short}", note))
        return entries


class _QwenBackend:
    available = QWEN_ASR_OK
    label = QWEN_ASR_LABEL
    missing_glyph = "⚪"
    supports_vad = False
    supports_auto_language = True
    download_note = (
        f"{QWEN_ASR_LABEL} downloads ~3.5 GB on first use. CPU is impractical for live; "
        "GPU recommended (loads in bfloat16 on cuda:0)."
    )

    def load(self, ctx):
        import torch
        cuda = torch.cuda.is_available()
        from qwen_asr import Qwen3ASRModel
        kwargs = {"max_new_tokens": 256}
        if cuda:
            kwargs["device_map"] = "cuda:0"
            kwargs["dtype"] = torch.bfloat16
        else:
            kwargs["device_map"] = "cpu"
            kwargs["dtype"] = torch.float32
        ctx.asr_model = Qwen3ASRModel.from_pretrained(ctx.model_name, **kwargs)
        ctx.asr_device = torch_device(cuda)

    def transcribe(self, ctx, audio_16k: np.ndarray) -> str:
        qwen_lang = (
            None if ctx.language in (None, LANG_AUTO)
            else QWEN_LANG_MAP.get(ctx.language)
        )
        results = ctx.asr_model.transcribe(
            audio=(audio_16k, ctx.TARGET_SAMPLE_RATE),
            language=qwen_lang,
        )
        if not results:
            return ""
        r = results[0] if isinstance(results, (list, tuple)) else results
        text = getattr(r, "text", None)
        if text is None and isinstance(r, dict):
            text = r.get("text", "")
        return (text or "").strip()

    def catalog_entries(self) -> list[tuple[str, str, str, str]]:
        entries = []
        for mid, note in [
            (QWEN_ASR_FASTEST, "faster"),
            (QWEN_ASR_BEST, "highest accuracy"),
        ]:
            entries.append((
                LIVE_BACKEND_QWEN,
                mid,
                f"{LIVE_BACKEND_QWEN} · {mid.rsplit('-', 1)[-1]}",
                f"{QWEN_LANGS_NOTE} · {note}",
            ))
        return entries


LIVE_BACKENDS = {
    LIVE_BACKEND_FW: _FWBackend(),
    LIVE_BACKEND_VOSK: _VoskBackend(),
    LIVE_BACKEND_NEMO: _NeMoBackend(),
    LIVE_BACKEND_PARAKEET: _ParakeetBackend(),
    LIVE_BACKEND_MOONSHINE: _MoonshineBackend(),
    LIVE_BACKEND_QWEN: _QwenBackend(),
}

def adapter_for(backend: str):
    adapter = LIVE_BACKENDS.get(backend)
    if adapter is None:
        raise RuntimeError(f"Unknown backend: {backend}")
    return adapter


def reports_word_timestamps(adapter) -> bool:
    return hasattr(adapter, "transcribe_words")


CATALOG_BACKEND, CATALOG_MODEL, CATALOG_LABEL, CATALOG_NOTE = range(4)

def build_model_catalog() -> list[tuple[str, str, str, str]]:
    cat: list[tuple[str, str, str, str]] = []
    for adapter in LIVE_BACKENDS.values():
        if adapter.available:
            cat.extend(adapter.catalog_entries())
    return cat

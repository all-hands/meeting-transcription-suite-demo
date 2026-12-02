import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from torch_helpers import (free_gpu, load_audio, release_chunk_cache, save_wav,
                           temp_wav_path)
from transcript_formats import Segment


PARAKEET_MIN_CHUNK_S = 20.0
PARAKEET_MAX_CHUNK_S = 30.0
PARAKEET_CUT_FRAME_S = 0.05
PARAKEET_BATCH = 8
PARAKEET_PAUSE_S = 0.8
PARAKEET_SENTENCE_MIN_S = 8.0
PARAKEET_SEGMENT_MAX_S = 20.0
_SENTENCE_END = (".", "?", "!")


def quiet_cut_points(audio, sr: int,
                     min_s: float = PARAKEET_MIN_CHUNK_S,
                     max_s: float = PARAKEET_MAX_CHUNK_S,
                     frame_s: float = PARAKEET_CUT_FRAME_S) -> list[int]:
    import numpy as np
    n_total = len(audio)
    frame = max(1, int(sr * frame_s))
    cuts, start = [0], 0
    while n_total - start > max_s * sr:
        lo, hi = start + int(min_s * sr), start + int(max_s * sr)
        window = np.asarray(audio[lo:hi], dtype=np.float64)
        n = len(window) // frame
        energy = (window[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        cuts.append(cut)
        start = cut
    cuts.append(n_total)
    return cuts


def words_to_segments(words: list[tuple[float, float, str]]) -> list[Segment]:
    segments: list[Segment] = []
    cur: list[tuple[float, float, str]] = []

    def flush():
        if cur:
            segments.append(Segment(start=cur[0][0], end=cur[-1][1],
                                    text="".join(w for _, _, w in cur).strip(),
                                    words=list(cur)))
            cur.clear()

    for w in words:
        if cur:
            length = cur[-1][1] - cur[0][0]
            if (w[0] - cur[-1][1] >= PARAKEET_PAUSE_S
                    or length >= PARAKEET_SEGMENT_MAX_S
                    or (length >= PARAKEET_SENTENCE_MIN_S
                        and cur[-1][2].rstrip().endswith(_SENTENCE_END))):
                flush()
        cur.append(w)
    flush()
    return segments


def _tokens_to_words(tokens: list[dict], offset: float) -> list[tuple[float, float, str]]:
    words: list[list] = []
    for t in tokens:
        tok = t["token"]
        if not words or tok.startswith(" "):
            words.append([offset + t["start"], offset + t["end"],
                          tok if tok.startswith(" ") else " " + tok])
        else:
            words[-1][1] = offset + t["end"]
            words[-1][2] += tok
    return [(a, e, w) for a, e, w in words if w.strip()]


def transcribe_parakeet(
    audio_path: str,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v3",
) -> list[Segment]:
    from transformers import AutoProcessor, ParakeetForTDT

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[parakeet] Loading {model_name} on {device} ...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = ParakeetForTDT.from_pretrained(model_name, dtype=dtype).to(device).eval()

    sr = processor.feature_extractor.sampling_rate
    waveform, _ = load_audio(audio_path, target_sr=sr)
    audio = waveform.squeeze(0).numpy()
    cuts = quiet_cut_points(audio, sr)
    spans = list(zip(cuts[:-1], cuts[1:]))
    print(f"[parakeet] Transcribing {len(spans)} pieces cut at pauses ...")

    words: list[tuple[float, float, str]] = []
    for b in range(0, len(spans), PARAKEET_BATCH):
        batch = spans[b:b + PARAKEET_BATCH]
        inputs = processor([audio[s:e] for s, e in batch], sampling_rate=sr,
                           return_tensors="pt").to(device)
        inputs["input_features"] = inputs["input_features"].to(dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, return_dict_in_generate=True)
        for (s, _), seq, dur in zip(batch, out.sequences, out.durations):
            _, stamps = processor.decode(seq.unsqueeze(0).cpu(),
                                         durations=dur.unsqueeze(0).cpu())
            words.extend(_tokens_to_words(stamps[0], s / sr))
        del inputs, out
        release_chunk_cache()

    segments = words_to_segments(words)
    print(f"[parakeet] Done — {len(segments)} segments, {len(words)} words")
    del model
    free_gpu()
    return segments


def transcribe_canary(
    audio_path: str,
    model_name: str = "nvidia/canary-1b-flash",
) -> list[Segment]:
    import nemo.collections.asr as nemo_asr

    NEMO_25_REQUIRED_MODELS = {
        "nvidia/canary-180m-flash",
        "nvidia/canary-1b-flash",
    }

    def _walk_exception_chain(exc: BaseException) -> str:
        parts = [f"{type(exc).__name__}: {exc}"]
        cur = exc
        while cur.__cause__ or cur.__context__:
            cur = cur.__cause__ or cur.__context__
            parts.append(f"  caused by {type(cur).__name__}: {cur}")
            if cur is exc:
                break
        return "\n".join(parts)

    print(f"[canary] Loading {model_name} ...")
    try:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name)
    except Exception as e:
        chain_text = _walk_exception_chain(e)
        is_canary2_model    = model_name in NEMO_25_REQUIRED_MODELS
        is_canary2_message  = "canary2" in chain_text or "Unknown prompt formatter" in chain_text
        is_abstract_typeerror = (
            isinstance(e, TypeError) and "abstract class ASRModel" in str(e)
        )
        if is_canary2_model or is_canary2_message or is_abstract_typeerror:
            raise RuntimeError(
                "\n"
                "============================================================\n"
                f"  Cannot load {model_name}\n"
                "============================================================\n"
                "This model likely uses the 'canary2' prompt format introduced\n"
                "after NeMo 2.0. Your installed NeMo can't load it. Upgrade with:\n\n"
                "  pip install -U 'nemo_toolkit[asr,tts]>=2.5.0'\n\n"
                "Or fall back to the older canary-1b, which works on any NeMo\n"
                "but is CC-BY-NC-4.0 (non-commercial use only):\n\n"
                "  --canary-model nvidia/canary-1b\n\n"
                f"Underlying error chain:\n{chain_text}\n"
                "============================================================"
            ) from e
        raise
    model.eval()

    print("[canary] Transcribing in 30-second chunks to prevent OOM ...")
    
    import torchaudio
    import tempfile
    import os
    
    waveform, sr = torchaudio.load(audio_path)
    chunk_len_s = 30
    chunk_samples = chunk_len_s * sr
    
    tmp_dir = tempfile.mkdtemp(prefix="canary_chunks_")
    chunk_paths = []

    for i in range(0, waveform.shape[1], chunk_samples):
        chunk = waveform[:, i:i+chunk_samples]
        chunk_path = os.path.join(tmp_dir, f"chunk_{i//chunk_samples:04d}.wav")
        save_wav(chunk_path, chunk, sr)
        chunk_paths.append(chunk_path)

    try:
        output = model.transcribe(chunk_paths, timestamps=True, batch_size=4)
        used_timestamps = True
    except (ValueError, TypeError, NotImplementedError) as e:
        msg = str(e).lower()
        if "timestamp" in msg or "prompt format" in msg:
            print(
                "[canary] Note: this model build does not support per-utterance "
                "timestamps; falling back to 30 s chunk-level segments. "
                "Speaker labels will be coarser. Use canary-1b-flash or "
                "canary-180m-flash for fine-grained timestamps.",
                flush=True,
            )
        else:
            print(f"[canary] timestamps=True failed ({type(e).__name__}: {e}); "
                  "falling back to chunk-level segments.", flush=True)
        output = model.transcribe(chunk_paths, batch_size=4)
        used_timestamps = False

    segments = []
    for i, res in enumerate(output):
        offset = i * chunk_len_s
        ts_dict = getattr(res, "timestamp", None)
        if used_timestamps and ts_dict and ts_dict.get("segment"):
            for ts in ts_dict["segment"]:
                text = (ts.get("segment") or ts.get("text") or "").strip()
                if text:
                    segments.append(Segment(
                        start=ts["start"] + offset,
                        end=ts["end"] + offset,
                        text=text,
                    ))
        else:
            text = res.text if hasattr(res, "text") else str(res)
            if text.strip():
                segments.append(Segment(
                    start=offset,
                    end=offset + chunk_len_s,
                    text=text.strip(),
                ))

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        f"[canary] Done — {len(segments)} segments "
        f"({'utterance-level' if used_timestamps else '30 s chunk-level'} timestamps)"
    )
    del model
    free_gpu()
    return segments


def transcribe_voxtral(
    audio_path: str,
    language: Optional[str] = None,
    model_name: str = "mistralai/Voxtral-Mini-3B-2507",
) -> list[Segment]:
    from transformers import VoxtralForConditionalGeneration, AutoProcessor

    print(f"[voxtral] Loading {model_name} ...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = VoxtralForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )

    waveform, sr = load_audio(audio_path, target_sr=16000)
    total_duration = waveform.shape[1] / sr

    chunk_seconds = 30
    chunk_samples = chunk_seconds * sr
    segments = []

    num_chunks = max(1, int((waveform.shape[1] + chunk_samples - 1) / chunk_samples))
    print(f"[voxtral] Processing {num_chunks} chunk(s) ({total_duration:.1f}s total) ...")

    for i in range(num_chunks):
        offset = i * chunk_samples
        chunk = waveform[:, offset : offset + chunk_samples]
        chunk_start = offset / sr

        tmp_path = temp_wav_path(f"voxtral_chunk_{i}")
        save_wav(tmp_path, chunk, sr)

        inputs = processor.apply_transcription_request(
            language=language or "en",
            audio=tmp_path,
            model_id=model_name
        )
        inputs = inputs.to("cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1000)

        decoded = processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        text = decoded[0].strip() if decoded else ""

        if text:
            chunk_end = min(chunk_start + chunk_seconds, total_duration)
            segments.append(Segment(start=chunk_start, end=chunk_end, text=text))

        os.remove(tmp_path)
        del inputs, outputs
        release_chunk_cache()

    print(f"[voxtral] Done — {len(segments)} segments")
    del model, processor
    free_gpu()
    return segments


def transcribe_whisper(
    audio_path: str,
    model_name: str = "turbo",
    language: Optional[str] = None,
) -> list[Segment]:
    import whisper

    print(f"[whisper] Loading model '{model_name}' ...")
    model = whisper.load_model(model_name)

    kwargs = {"word_timestamps": True, "verbose": False}
    if language:
        kwargs["language"] = language

    print("[whisper] Transcribing ...")
    result = model.transcribe(audio_path, **kwargs)

    segments = []
    for seg in result.get("segments", []):
        segments.append(Segment(
            start=seg["start"],
            end=seg["end"],
            text=seg["text"].strip(),
        ))

    print(f"[whisper] Done — {len(segments)} segments")
    del model
    free_gpu()
    return segments


def transcribe_faster_whisper(
    audio_path: str,
    model_name: str = "large-v3-turbo",
    language: Optional[str] = None,
    beam_size: int = 5,
) -> list[Segment]:
    import torch
    from faster_whisper import WhisperModel  # type: ignore

    device       = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"[faster-whisper] Loading '{model_name}' on {device} ({compute_type}) …")
    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    print("[faster-whisper] Transcribing …")
    seg_iter, info = model.transcribe(
        audio_path,
        beam_size=beam_size,
        language=language or None,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )

    segments = [
        Segment(
            start=s.start, end=s.end, text=s.text.strip(),
            words=[(w.start, w.end, w.word)
                   for w in (s.words or []) if w.word.strip()],
        )
        for s in seg_iter
        if s.text.strip()
    ]
    print(f"[faster-whisper] Done — {len(segments)} segments "
          f"(detected language: {info.language}, prob={info.language_probability:.2f})")
    del model
    free_gpu()
    return segments


GRANITE_SYSTEM_PROMPT = ("Knowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\n"
                         "You are Granite, developed by IBM. You are a helpful AI assistant")
GRANITE_ASR_PROMPT = "<|audio|> can you transcribe the speech into a written format?"
GRANITE_REPETITION_PENALTY = 1.0


def transcribe_granite(
    audio_path: str,
    language: Optional[str] = None,
    model_name: str = "ibm-granite/granite-speech-3.3-2b",
    trust_remote_code: bool = False,
) -> list[Segment]:
    import torch
    import torchaudio
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq  # type: ignore

    print(f"[granite] Loading {model_name} …")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    model.eval()

    target_sr   = 16000
    chunk_len_s = 30

    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        sr = target_sr

    chunk_samples = chunk_len_s * sr
    total_samples = waveform.shape[1]
    n_chunks      = (total_samples + chunk_samples - 1) // chunk_samples
    print(f"[granite] Transcribing in {chunk_len_s}-second chunks ({n_chunks} chunks total) …")

    tokenizer = processor.tokenizer
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": GRANITE_SYSTEM_PROMPT},
         {"role": "user", "content": GRANITE_ASR_PROMPT}],
        tokenize=False, add_generation_prompt=True)

    segments: list[Segment] = []
    for i in range(n_chunks):
        start_s = i * chunk_len_s
        chunk = waveform[:, i * chunk_samples : (i + 1) * chunk_samples]
        end_s = start_s + chunk.shape[1] / sr

        if chunk.abs().max().item() < 1e-4:
            continue

        audio_np = chunk.squeeze(0).numpy()
        inputs = processor(prompt, audio_np, device=str(model.device), return_tensors="pt")
        inputs = inputs.to(model.device)

        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                           num_beams=1, repetition_penalty=GRANITE_REPETITION_PENALTY)

        new_tokens = generated_ids[0, inputs["input_ids"].shape[-1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if text:
            segments.append(Segment(start=round(start_s, 3),
                                    end=round(end_s, 3), text=text))

        print(f"[granite] chunk {i + 1}/{n_chunks}  "
              f"({start_s:6.1f}s – {end_s:6.1f}s)  {len(text.split()):3d} words")

        del inputs, generated_ids
        release_chunk_cache()

    print(f"[granite] Done — {len(segments)} segments")
    del model, processor
    free_gpu()
    return segments



def transcribe_canary_qwen(
    audio_path: str,
    model_name: str = "nvidia/canary-qwen-2.5b",
) -> list[Segment]:
    try:
        from nemo.collections.speechlm2.models import SALM  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "\n"
            "============================================================\n"
            "  canary_qwen backend unavailable\n"
            "============================================================\n"
            f"Cannot import nemo.collections.speechlm2.models.SALM ({e}).\n\n"
            "This backend requires NVIDIA NeMo >= 2.5.0. Upgrade with one of:\n\n"
            "  pip install -U 'nemo_toolkit[asr,tts]>=2.5.0'\n"
            "  pip install 'nemo_toolkit[asr,tts] @ git+https://github.com/NVIDIA/NeMo.git'\n\n"
            "Then re-run. Note that upgrading NeMo may also affect the\n"
            "parakeet and canary backends — they should remain compatible\n"
            "but verify with a quick smoke test after the upgrade.\n"
            "============================================================"
        )

    import os
    import shutil
    import tempfile
    import torchaudio

    print(f"[canary-qwen] Loading {model_name} ...")
    model = SALM.from_pretrained(model_name)
    model.eval()

    target_sr   = 16000
    chunk_len_s = 30

    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        sr = target_sr

    chunk_samples = chunk_len_s * sr
    total_samples = waveform.shape[1]
    n_chunks      = (total_samples + chunk_samples - 1) // chunk_samples
    print(f"[canary-qwen] Transcribing in {chunk_len_s}-second chunks ({n_chunks} chunks total) …")

    audio_tag = getattr(model, "audio_locator_tag", "<|audioplaceholder|>")

    segments: list[Segment] = []
    tmp_dir = tempfile.mkdtemp(prefix="canary_qwen_")
    try:
        for i in range(n_chunks):
            start_s = i * chunk_len_s
            chunk = waveform[:, i * chunk_samples : (i + 1) * chunk_samples]
            end_s = start_s + chunk.shape[1] / sr

            if chunk.abs().max().item() < 1e-4:
                continue

            chunk_path = os.path.join(tmp_dir, f"chunk_{i:04d}.wav")
            save_wav(chunk_path, chunk, sr)

            answer_ids = model.generate(
                prompts=[[
                    {
                        "role": "user",
                        "content": f"Transcribe the following: {audio_tag}",
                        "audio": [chunk_path],
                    },
                ]],
                max_new_tokens=400,
            )
            text = model.tokenizer.ids_to_text(answer_ids[0].cpu()).strip()
            if text:
                segments.append(Segment(start=round(start_s, 3),
                                        end=round(end_s, 3), text=text))

            print(f"[canary-qwen] chunk {i + 1}/{n_chunks}  "
                  f"({start_s:6.1f}s – {end_s:6.1f}s)  {len(text.split()):3d} words")

            del answer_ids
            release_chunk_cache()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[canary-qwen] Done — {len(segments)} segments")
    del model
    free_gpu()
    return segments


def transcribe_moonshine(
    audio_path: str,
    language: Optional[str] = None,
    model_name: str = "UsefulSensors/moonshine-base",
) -> list[Segment]:
    if language and not language.lower().startswith("en"):
        print(f"[moonshine] Warning: model is English-only; '{language}' will be ignored.",
              file=sys.stderr)

    import torch
    import torchaudio
    from transformers import AutoProcessor, MoonshineForConditionalGeneration  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32

    print(f"[moonshine] Loading {model_name} on {device} ({dtype}) ...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = MoonshineForConditionalGeneration.from_pretrained(model_name).to(device).to(dtype)
    model.eval()

    target_sr   = processor.feature_extractor.sampling_rate
    chunk_len_s = 30

    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        sr = target_sr

    chunk_samples = chunk_len_s * sr
    total_samples = waveform.shape[1]
    n_chunks      = (total_samples + chunk_samples - 1) // chunk_samples
    print(f"[moonshine] Transcribing in {chunk_len_s}-second chunks ({n_chunks} chunks total) …")

    token_limit_factor = 6.5 / target_sr

    segments: list[Segment] = []
    for i in range(n_chunks):
        start_s = i * chunk_len_s
        chunk = waveform[:, i * chunk_samples : (i + 1) * chunk_samples]
        end_s = start_s + chunk.shape[1] / sr

        if chunk.abs().max().item() < 1e-4:
            continue

        audio_np = chunk.squeeze(0).numpy()
        inputs = processor(audio_np, sampling_rate=sr, return_tensors="pt")
        inputs = inputs.to(device, dtype)

        seq_lens = inputs.attention_mask.sum(dim=-1)
        max_length = max(8, int((seq_lens * token_limit_factor).max().item()))

        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_length=max_length)

        text = processor.decode(generated_ids[0], skip_special_tokens=True).strip()
        if text:
            segments.append(Segment(start=round(start_s, 3),
                                    end=round(end_s, 3), text=text))

        print(f"[moonshine] chunk {i + 1}/{n_chunks}  "
              f"({start_s:6.1f}s – {end_s:6.1f}s)  {len(text.split()):3d} words")

        del inputs, generated_ids
        release_chunk_cache()

    print(f"[moonshine] Done — {len(segments)} segments")
    del model, processor
    free_gpu()
    return segments


@dataclass(frozen=True)
class Backend:
    fn: Callable[..., list[Segment]]
    kwargs: Callable[[Any], dict]


def _no_kwargs(args: Any) -> dict:
    return {}


BACKENDS: dict[str, Backend] = {
    "parakeet":       Backend(transcribe_parakeet, _no_kwargs),
    "canary":         Backend(transcribe_canary,
                              lambda a: {"model_name": a.canary_model}),
    "canary_qwen":    Backend(transcribe_canary_qwen,
                              lambda a: {"model_name": a.canary_qwen_model}),
    "voxtral":        Backend(transcribe_voxtral,
                              lambda a: {"language": a.language}),
    "faster_whisper": Backend(transcribe_faster_whisper,
                              lambda a: {"model_name": a.fw_model, "language": a.language}),
    "whisper":        Backend(transcribe_whisper,
                              lambda a: {"model_name": a.whisper_model, "language": a.language}),
    "granite":        Backend(transcribe_granite,
                              lambda a: {"language": a.language, "model_name": a.granite_model,
                                         "trust_remote_code": a.trust_remote_code}),
    "moonshine":      Backend(transcribe_moonshine,
                              lambda a: {"language": a.language, "model_name": a.moonshine_model}),
}

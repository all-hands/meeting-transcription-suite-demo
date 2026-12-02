import re
from dataclasses import dataclass
from typing import Optional

from transcript_formats import Segment, merge_transcription_with_diarization

PYANNOTE_DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"


@dataclass
class DiarizationParams:
    hf_token: str
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    model: Optional[str] = None
    language: Optional[str] = None
    vad_min_dur_on: float = 0.0
    vad_min_dur_off: float = 0.0
    clust_threshold: Optional[float] = None
    min_cluster_size: Optional[int] = None


def pyannote_turns(audio_path: str, params: DiarizationParams) -> list[dict]:
    import torch
    from torch_helpers import free_gpu

    from pyannote.audio import Pipeline

    hf_token = params.hf_token
    num_speakers = params.num_speakers
    min_speakers = params.min_speakers
    max_speakers = params.max_speakers
    model_name = PYANNOTE_DEFAULT_MODEL if params.model is None else params.model

    print(f"[diarization] Loading pipeline: {model_name}")
    try:
        pipeline = Pipeline.from_pretrained(model_name, token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(model_name, use_auth_token=hf_token)

    if pipeline is None:
        seg_model = "pyannote/segmentation-3.0"
        raise RuntimeError(
            "\n"
            "============================================================\n"
            "  Diarization pipeline failed to load (returned None)\n"
            "============================================================\n"
            f"Model: {model_name}\n\n"
            "This almost always means one of the following:\n\n"
            "  1. You have not accepted the user conditions for the gated\n"
            "     pyannote models. Open BOTH pages while logged in to HF\n"
            "     and click 'Agree and access repository':\n"
            f"        - https://hf.co/{model_name}\n"
            f"        - https://hf.co/{seg_model}\n\n"
            "  2. Your HuggingFace token does not have permission to read\n"
            "     public gated repositories. Create / edit a token at\n"
            "     https://hf.co/settings/tokens and ensure the box\n"
            "     'Read access to contents of all public gated repos\n"
            "     you can access' is enabled, then pass it via --hf-token.\n\n"
            "  3. Network / cache issue. Try clearing\n"
            "     ~/.cache/huggingface/hub/models--pyannote--* and retry.\n\n"
            "Tip: you can also re-run with --skip-diarization to get a\n"
            "transcript without speaker labels.\n"
            "============================================================"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

    print(f"[diarization] Processing ({kwargs or 'auto speaker count'}) ...")
    diarization = pipeline(audio_path, **kwargs)

    annotation = getattr(diarization, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(diarization, "speaker_diarization", diarization)

    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker,
        })

    speakers_found = len({t["speaker"] for t in turns})
    print(f"[diarization] Done — {speakers_found} speakers, {len(turns)} segments")

    del pipeline, diarization, annotation
    free_gpu()

    return turns


def run_pyannote_diarization(audio_path: str, asr_segments: list[Segment],
                             params: DiarizationParams) -> list[Segment]:
    return merge_transcription_with_diarization(
        asr_segments, pyannote_turns(audio_path, params))


def _align_asr_words(audio_path: str, asr_segments: list[Segment],
                     language: Optional[str], device: str, tag: str):
    import whisperx
    from torch_helpers import free_gpu

    print(f"[{tag}] Loading audio and converting segments...")
    audio = whisperx.load_audio(audio_path)
    wx_segments = [{"start": s.start, "end": s.end, "text": s.text} for s in asr_segments]

    print(f"[{tag}] Loading alignment model for language: {language or 'en'}...")
    model_a, metadata = whisperx.load_align_model(language_code=language or "en", device=device)

    print(f"[{tag}] Aligning ASR segments with audio...")
    aligned = whisperx.align(wx_segments, model_a, metadata, audio, device, return_char_alignments=False)

    del model_a
    free_gpu()
    return audio, aligned


def _assign_words(diarize_segments, aligned, tag: str) -> list[Segment]:
    import whisperx

    print(f"[{tag}] Assigning speakers to word-level segments...")
    result = whisperx.assign_word_speakers(diarize_segments, aligned)
    final_segments = words_to_segments(result["segments"])
    print(f"[{tag}] Done — generated {len(final_segments)} speaker-assigned segments")
    return final_segments


def words_to_segments(segments: list[dict]) -> list[Segment]:
    final_segments = []
    for seg in segments:
        if "words" in seg and seg["words"]:
            current_spk = None
            current_words = []
            current_start = None
            current_end = None

            for w in seg["words"]:
                spk = w.get("speaker", seg.get("speaker", "UNKNOWN"))

                if current_spk is None:
                    current_spk = spk
                    current_start = w.get("start", seg["start"])

                if spk != current_spk:
                    text = " ".join(current_words)
                    text = re.sub(r'\s+([.,!?;\':])', r'\1', text)
                    final_segments.append(Segment(
                        start=current_start,
                        end=current_end if current_end else w.get("start", seg["start"]),
                        text=text.strip(),
                        speaker=current_spk
                    ))
                    current_spk = spk
                    current_words = []
                    current_start = w.get("start", current_end if current_end else seg["start"])

                current_words.append(w["word"].strip())
                current_end = w.get("end", current_start)

            if current_words:
                text = " ".join(current_words)
                text = re.sub(r'\s+([.,!?;\':])', r'\1', text)
                final_segments.append(Segment(
                    start=current_start,
                    end=current_end if current_end else seg["end"],
                    text=text.strip(),
                    speaker=current_spk
                ))
        else:
            final_segments.append(Segment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"],
                speaker=seg.get("speaker", "UNKNOWN")
            ))
    return final_segments


def run_whisperx_diarization(audio_path: str, asr_segments: list[Segment],
                             params: DiarizationParams) -> list[Segment]:
    import whisperx
    import torch
    from torch_helpers import free_gpu

    hf_token = params.hf_token
    num_speakers = params.num_speakers
    min_speakers = params.min_speakers
    max_speakers = params.max_speakers
    vad_min_dur_on = params.vad_min_dur_on
    vad_min_dur_off = params.vad_min_dur_off
    clust_threshold = params.clust_threshold
    min_cluster_size = params.min_cluster_size

    device = "cuda" if torch.cuda.is_available() else "cpu"

    audio, aligned = _align_asr_words(audio_path, asr_segments, params.language, device, "whisperx")

    print("[whisperx] Running diarization pipeline...")
    import whisperx.diarize
    try:
        diarize_model = whisperx.diarize.DiarizationPipeline(use_auth_token=hf_token, device=device)
    except TypeError:
        diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)

    needs_tuning = (vad_min_dur_on > 0.0 or vad_min_dur_off > 0.0
                    or clust_threshold is not None or min_cluster_size is not None)
    if needs_tuning:
        pyannote_params = diarize_model.model.parameters(instantiated=True)
        if vad_min_dur_on > 0.0 or vad_min_dur_off > 0.0:
            print(f"[whisperx] Tuning Pyannote VAD segmentation (min_duration_on={vad_min_dur_on}, min_duration_off={vad_min_dur_off})...")
            if "segmentation" not in pyannote_params:
                pyannote_params["segmentation"] = {}
            if vad_min_dur_on > 0.0:
                pyannote_params["segmentation"]["min_duration_on"] = vad_min_dur_on
            if vad_min_dur_off > 0.0:
                pyannote_params["segmentation"]["min_duration_off"] = vad_min_dur_off
        if clust_threshold is not None or min_cluster_size is not None:
            if "clustering" not in pyannote_params:
                pyannote_params["clustering"] = {}
            if clust_threshold is not None:
                pyannote_params["clustering"]["threshold"] = clust_threshold
                print(f"[whisperx] Clustering threshold: {clust_threshold}")
            if min_cluster_size is not None:
                pyannote_params["clustering"]["min_cluster_size"] = min_cluster_size
                print(f"[whisperx] Min cluster size: {min_cluster_size}")
        diarize_model.model.instantiate(pyannote_params)

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

    diarize_segments = diarize_model(audio, **kwargs)

    final_segments = _assign_words(diarize_segments, aligned, "whisperx")

    del diarize_model
    free_gpu()

    return final_segments


DIARIZATION_ADAPTERS = {
    "whisperx": run_whisperx_diarization,
    "pyannote": run_pyannote_diarization,
}

import sys
from pathlib import Path
from typing import Callable, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from transcript_formats import Segment, format_timestamp
from llm_transport import LLM_DEFAULT_MODEL, provider_chat
from cache_utils import cache_get, cache_key, cache_put, pipeline_cache_dir

AGGRESSIVENESS_LEVELS = ("gentle", "standard", "ruthless")
PROCESSING_MODES = ("chronological", "per-speaker")

PROMPT_VERSION = "2026-05-01.v1-condense"
CONDENSE_TIMEOUT_S = 180
_CACHE_DIR = pipeline_cache_dir("condense")


def _build_system_prompt(aggressiveness: str, include_timestamps: bool) -> str:
    base = (
        "You are a transcript condensation assistant. The input is a raw or polished "
        "block of conversation transcript. Each line starts with a timestamp and speaker name.\n\n"
    )

    if aggressiveness == "gentle":
        aggr = (
            "Your job is to compress the text gently. Remove filler words, conversational "
            "rambling, false starts, and repetitions. Keep the output as continuous prose or "
            "dialogue, preserving as much original detail and nuance as possible."
        )
    elif aggressiveness == "standard":
        aggr = (
            "Your job is to extract distinct propositions. Compress the text by removing filler "
            "and conversational rambling. You MUST preserve every single distinct point, argument, "
            "or piece of feedback. Output one bullet point for every unique idea. Do not drop ideas."
        )
    else:
        aggr = (
            "Your job is to provide a ruthless executive summary. Merge similar points even across "
            "different speakers. Output only the absolute core, actionable takeaways as bullet points. "
            "Be brutally concise."
        )

    ts_rule = ""
    if include_timestamps:
        ts_rule = (
            "\n\nCRITICAL REQUIREMENT: For every point or summary block you output, you MUST append "
            "the original timestamp reference in brackets at the end of the line. "
            "Example: - The new dashboard UI is clunky and slow [14:20 - 14:35]"
        )

    return f"{base}{aggr}{ts_rule}\n\nDo NOT add introductory or concluding conversational text. Output ONLY the condensed result."


def _llm_condense(
    text: str,
    system_prompt: str,
    provider: str,
    model: str,
    api_key: Optional[str] = None,
) -> str:
    return provider_chat(
        provider=provider,
        system=system_prompt,
        user=text,
        model=model,
        api_key=api_key,
        max_tokens=2048,
        temperature=0.2,
        timeout=CONDENSE_TIMEOUT_S,
    )


def chunk_chronological(segments: list[Segment], duration_s: float = 300) -> list[list[Segment]]:
    chunks = []
    current_chunk = []
    chunk_start = -1.0

    for seg in segments:
        if not current_chunk:
            chunk_start = seg.start
            current_chunk.append(seg)
        else:
            if seg.start - chunk_start > duration_s:
                chunks.append(current_chunk)
                current_chunk = [seg]
                chunk_start = seg.start
            else:
                current_chunk.append(seg)
                
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def chunk_per_speaker(segments: list[Segment], max_segs: int = 40) -> list[list[Segment]]:
    speaker_map = {}
    for seg in segments:
        spk = seg.speaker or "UNKNOWN"
        if spk not in speaker_map:
            speaker_map[spk] = []
        speaker_map[spk].append(seg)
        
    chunks = []
    for spk_segs in speaker_map.values():
        for i in range(0, len(spk_segs), max_segs):
            chunks.append(spk_segs[i:i+max_segs])
    return chunks


def condense_transcript(
    segments: list[Segment],
    mode: str = "chronological",
    aggressiveness: str = "standard",
    include_timestamps: bool = True,
    provider: str = "ollama",
    model: Optional[str] = None,
    use_cache: bool = True,
    api_key: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, int], None]] = None,
) -> str:
    if mode == "chronological":
        chunks = chunk_chronological(segments, duration_s=300)
    else:
        chunks = chunk_per_speaker(segments, max_segs=40)

    total_chunks = len(chunks)
    cache_hits = 0
    final_output = []

    sys_prompt = _build_system_prompt(aggressiveness, include_timestamps)
    eff_mod = model or LLM_DEFAULT_MODEL.get(provider, "n/a")

    for i, chunk in enumerate(chunks, start=1):
        lines = []
        for s in chunk:
            ts = f"[{format_timestamp(s.start)} - {format_timestamp(s.end)}]"
            spk = f"[{s.speaker}] " if s.speaker else ""
            lines.append(f"{ts} {spk}{s.text}")
        chunk_text = "\n".join(lines)

        key = cache_key(
            PROMPT_VERSION,
            text=chunk_text, mode=mode, aggr=aggressiveness, ts=include_timestamps,
            provider=provider, model=eff_mod,
        )

        cached = None
        if use_cache:
            cached = cache_get(_CACHE_DIR, key)

        if cached is not None:
            cache_hits += 1
            res = cached
        else:
            try:
                res = _llm_condense(chunk_text, sys_prompt, provider, eff_mod,
                                    api_key=api_key)
                if not res.strip():
                    raise RuntimeError("the LLM returned an empty reply")
                cache_put(_CACHE_DIR, key, res)
            except Exception as e:
                print(f"[condense] LLM failed on chunk {i} ({type(e).__name__}: {e})", file=sys.stderr)
                res = f"[ERROR processing chunk {i}: {e}]"

        if mode == "chronological":
            final_output.append(f"### Part {i}\n{res}\n")
        else:
            spk_name = chunk[0].speaker or "UNKNOWN"
            final_output.append(f"### {spk_name} (Part {i})\n{res}\n")

        if progress_cb:
            progress_cb(i, total_chunks, cache_hits)

    return "\n".join(final_output)

def calculate_compression(original_segments: list[Segment], condensed_text: str) -> dict:
    orig_words = sum(len(s.text.split()) for s in original_segments)
    cond_words = len(condensed_text.split())
    ratio = 0.0
    if orig_words > 0:
        ratio = (orig_words - cond_words) / orig_words * 100
    return {"original": orig_words, "condensed": cond_words, "ratio": ratio}

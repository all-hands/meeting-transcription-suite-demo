from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from transcript_formats import Segment


SHORT_SEGMENT_S = 0.5
RAPID_SWITCH_GAP_S = 0.3
HALLUCINATION_REPEATS = 5

def merge_adjacent_same_speaker(
    segments: list[Segment],
    gap_threshold_s: float = 2.0,
) -> list[Segment]:
    if not segments:
        return []

    merged = [Segment(
        start=segments[0].start, end=segments[0].end,
        text=segments[0].text, speaker=segments[0].speaker,
    )]

    for seg in segments[1:]:
        prev = merged[-1]
        same_speaker = (seg.speaker == prev.speaker)
        gap = seg.start - prev.end

        if same_speaker and gap <= gap_threshold_s:
            merged[-1] = Segment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=(prev.text + " " + seg.text).strip(),
                speaker=prev.speaker,
            )
        else:
            merged.append(Segment(
                start=seg.start, end=seg.end,
                text=seg.text, speaker=seg.speaker,
            ))

    return merged


def absorb_short_segments(
    segments: list[Segment],
    min_duration_s: float = 0.5,
) -> list[Segment]:
    if len(segments) <= 1:
        return list(segments)

    result = []
    skip = set()

    for i, seg in enumerate(segments):
        if i in skip:
            continue

        duration = seg.end - seg.start
        if duration >= min_duration_s or not seg.text.strip():
            result.append(Segment(
                start=seg.start, end=seg.end,
                text=seg.text, speaker=seg.speaker,
            ))
            continue

        absorbed = False

        if result:
            prev = result[-1]
            if prev.speaker == seg.speaker:
                result[-1] = Segment(
                    start=prev.start, end=max(prev.end, seg.end),
                    text=(prev.text + " " + seg.text).strip(),
                    speaker=prev.speaker,
                )
                absorbed = True

        if not absorbed and i + 1 < len(segments):
            nxt = segments[i + 1]
            if nxt.speaker == seg.speaker:
                segments[i + 1] = Segment(
                    start=seg.start, end=nxt.end,
                    text=(seg.text + " " + nxt.text).strip(),
                    speaker=nxt.speaker,
                )
                absorbed = True

        if not absorbed:
            if result:
                prev = result[-1]
                result[-1] = Segment(
                    start=prev.start, end=max(prev.end, seg.end),
                    text=(prev.text + " " + seg.text).strip(),
                    speaker=prev.speaker,
                )
            else:
                result.append(Segment(
                    start=seg.start, end=seg.end,
                    text=seg.text, speaker=seg.speaker,
                ))

    return result


_REPEATED_WORD_RE = re.compile(
    r'\b(\w+)(?:\s+\1){4,}\b',
    flags=re.IGNORECASE,
)

_REPEATED_PHRASE_RE = re.compile(
    r'((?:\b\w+\b\s+){1,3}\b\w+\b)(?:\s+\1){2,}',
    flags=re.IGNORECASE,
)


def is_hallucination(text: str, repeat_threshold: int = HALLUCINATION_REPEATS) -> bool:
    if not text or not text.strip():
        return False

    words = text.strip().split()
    if len(words) < 3:
        return False

    from collections import Counter
    counts = Counter(w.lower() for w in words)
    most_common_word, most_common_count = counts.most_common(1)[0]
    if most_common_count / len(words) > 0.8 and len(words) >= repeat_threshold:
        return True

    if _REPEATED_WORD_RE.search(text):
        return True
    if _REPEATED_PHRASE_RE.search(text):
        return True

    return False


def filter_hallucinations(
    segments: list[Segment],
    repeat_threshold: int = HALLUCINATION_REPEATS,
) -> tuple[list[Segment], list[Segment]]:
    kept = []
    removed = []
    for seg in segments:
        if is_hallucination(seg.text, repeat_threshold):
            removed.append(seg)
        else:
            kept.append(seg)
    return kept, removed


def reassign_speaker(
    segments: list[Segment],
    old_speaker: str,
    new_speaker: str,
) -> list[Segment]:
    return [
        Segment(
            start=s.start, end=s.end, text=s.text,
            speaker=new_speaker if s.speaker == old_speaker else s.speaker,
        )
        for s in segments
    ]


def merge_speakers(
    segments: list[Segment],
    speakers_to_merge: list[str],
    target_speaker: str,
) -> list[Segment]:
    merge_set = set(speakers_to_merge)
    result = [
        Segment(
            start=s.start, end=s.end, text=s.text,
            speaker=target_speaker if s.speaker in merge_set else s.speaker,
        )
        for s in segments
    ]
    return merge_adjacent_same_speaker(result)


@dataclass
class DiarizationQuality:
    total_segments: int = 0
    total_speakers: int = 0
    short_segments: int = 0
    rapid_switches: int = 0
    hallucination_candidates: int = 0
    speaker_segment_counts: dict = field(default_factory=dict)


def analyze_quality(segments: list[Segment]) -> DiarizationQuality:
    q = DiarizationQuality()
    q.total_segments = len(segments)

    speakers = set()
    speaker_counts: dict[str, int] = {}

    for i, seg in enumerate(segments):
        duration = seg.end - seg.start
        spk = seg.speaker or "UNKNOWN"
        speakers.add(spk)
        speaker_counts[spk] = speaker_counts.get(spk, 0) + 1

        if duration < SHORT_SEGMENT_S:
            q.short_segments += 1

        if is_hallucination(seg.text):
            q.hallucination_candidates += 1

        if i > 0:
            prev = segments[i - 1]
            if prev.speaker != seg.speaker and (seg.start - prev.end) < RAPID_SWITCH_GAP_S:
                q.rapid_switches += 1

    q.total_speakers = len(speakers)
    q.speaker_segment_counts = speaker_counts
    return q


def full_cleanup(
    segments: list[Segment],
    merge_same_speaker: bool = True,
    merge_gap_s: float = 2.0,
    absorb_short: bool = True,
    min_duration_s: float = SHORT_SEGMENT_S,
    remove_hallucinations: bool = True,
    hallucination_threshold: int = HALLUCINATION_REPEATS,
) -> tuple[list[Segment], dict]:
    original_count = len(segments)
    removed_hallucinations = []

    result = list(segments)

    if remove_hallucinations:
        result, removed_hallucinations = filter_hallucinations(
            result, hallucination_threshold
        )

    if merge_same_speaker:
        result = merge_adjacent_same_speaker(result, merge_gap_s)

    if absorb_short:
        result = absorb_short_segments(result, min_duration_s)

    stats = {
        "original_segments": original_count,
        "cleaned_segments": len(result),
        "removed_hallucinations": len(removed_hallucinations),
        "reduction_pct": (
            (original_count - len(result)) / max(original_count, 1) * 100
        ),
    }

    return result, stats

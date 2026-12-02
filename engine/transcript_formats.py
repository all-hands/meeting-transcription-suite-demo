import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    words: list[tuple[float, float, str]] = field(default_factory=list)


_SEC_PER_HOUR = 3600


def format_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    h, rest = divmod(total_ms, _SEC_PER_HOUR * 1000)
    m, rest = divmod(rest, 60_000)
    return f"{h:02d}:{m:02d}:{rest // 1000:02d}.{rest % 1000:03d}"


def timestamp_to_seconds(ts: str) -> float:
    ts = ts.replace(",", ".")
    parts = ts.split(":")
    try:
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * _SEC_PER_HOUR + int(m) * 60 + float(s)
        if len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        return float(parts[0])
    except ValueError:
        return 0.0


CUE_ARROW_CORE = "-->"
CUE_ARROW = f" {CUE_ARROW_CORE} "
_CUE_TIMING_RE = re.compile(
    r'([\d:.,]+)\s*' + re.escape(CUE_ARROW_CORE) + r'\s*([\d:.,]+)')

SPEAKER_TAG_FMT = "[{}]"
_SPEAKER_TAG_RE = re.compile(r'\[([^\]]+)\]\s*(.*)', re.DOTALL)

VTT_VOICE_FMT = "<v {}>"
_VTT_VOICE_RE = re.compile(r'<v(?:\.[^\s>]*)*\s+([^>]+)>')
_VTT_INLINE_RE = re.compile(
    r'</v\s*>|</?(?:b|i|u|c|ruby|rt|lang)(?:\.[^\s>]*)*(?:\s[^>]*)?>'
    r'|<\d+:\d+(?::\d+)?[.,]\d+>')

_TXT_LINE_RE = re.compile(
    r'^\[(\d+:\d+(?::\d+)?(?:[.,]\d+)?)\s*' + re.escape(CUE_ARROW_CORE)
    + r'\s*(\d+:\d+(?::\d+)?(?:[.,]\d+)?)\]\s*(.*)')

_DIALOGUE_LINE_STRICT_RE = re.compile(
    r'^(?P<speaker>[A-Z][A-Z0-9_ ]*)\s*:\s*(?P<text>.+)$')

SRT_BLOCK_SEP = "\n\n"
_SRT_BLOCK_SPLIT_RE = re.compile(r'\n[ \t]*\n')


def _split_speaker_tag(body: str) -> tuple[Optional[str], str]:
    tagged = _SPEAKER_TAG_RE.match(body)
    if tagged:
        return tagged.group(1).strip(), tagged.group(2)
    return None, body


def _normalise(text: str) -> str:
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_txt(text: str) -> list[Segment]:
    segments: list[Segment] = []
    for raw_line in _normalise(text).strip().split('\n'):
        line = raw_line.strip()
        if not line:
            continue
        m = _TXT_LINE_RE.match(line)
        if not m:
            if segments:
                prev = segments[-1]
                segments[-1] = Segment(
                    prev.start, prev.end,
                    (prev.text + " " + line).strip(), prev.speaker,
                )
            continue
        start, end, rest = m.groups()
        speaker, body = _split_speaker_tag(rest)
        segments.append(Segment(
            start=timestamp_to_seconds(start),
            end=timestamp_to_seconds(end),
            speaker=speaker,
            text=body.strip(),
        ))
    return segments


def parse_srt(text: str) -> list[Segment]:
    segments: list[Segment] = []
    blocks = _SRT_BLOCK_SPLIT_RE.split(_normalise(text).strip())
    for block in blocks:
        lines = block.strip().split('\n')
        ts_idx = next(
            (i for i, ln in enumerate(lines[:2]) if _CUE_TIMING_RE.match(ln)),
            None)
        if ts_idx is None:
            continue
        start_str, end_str = _CUE_TIMING_RE.match(lines[ts_idx]).groups()
        body = ' '.join(ln.strip() for ln in lines[ts_idx + 1:])
        speaker, body = _split_speaker_tag(body)
        segments.append(Segment(
            start=timestamp_to_seconds(start_str),
            end=timestamp_to_seconds(end_str),
            speaker=speaker,
            text=body.strip(),
        ))
    return segments


def _vtt_cue_segments(start: float, end: float,
                      text_lines: list[str]) -> list[Segment]:
    body = _VTT_INLINE_RE.sub('', ' '.join(text_lines))
    voices = list(_VTT_VOICE_RE.finditer(body))
    parts: list[tuple[Optional[str], str]] = []
    if not voices:
        parts.append(_split_speaker_tag(body))
    else:
        if body[:voices[0].start()].strip():
            parts.append(_split_speaker_tag(body[:voices[0].start()]))
        for k, voice in enumerate(voices):
            stop = voices[k + 1].start() if k + 1 < len(voices) else len(body)
            parts.append((voice.group(1).strip(), body[voice.end():stop]))
    parts = [(who, said.strip()) for who, said in parts if said.strip()]
    if len(parts) <= 1:
        return [Segment(start=start, end=end, speaker=who, text=said)
                for who, said in parts]
    weights = [len(said.split()) for _, said in parts]
    total, done = sum(weights), 0
    segments = []
    for (who, said), weight in zip(parts, weights):
        seg_start = start + (end - start) * done / total
        done += weight
        seg_end = start + (end - start) * done / total
        segments.append(Segment(start=seg_start, end=seg_end,
                                speaker=who, text=said))
    return segments


def parse_vtt(text: str) -> list[Segment]:
    segments: list[Segment] = []
    lines = _normalise(text).strip().split('\n')
    i = 0
    while i < len(lines):
        timing = _CUE_TIMING_RE.match(lines[i].strip())
        if timing:
            start = timestamp_to_seconds(timing.group(1))
            end = timestamp_to_seconds(timing.group(2))
            i += 1
            text_lines = []
            while i < len(lines) and lines[i].strip():
                text_lines.append(lines[i].strip())
                i += 1
            segments.extend(_vtt_cue_segments(start, end, text_lines))
        i += 1
    return segments


def parse_json(text: str) -> list[Segment]:
    items = json.loads(_normalise(text))
    if not isinstance(items, list):
        raise ValueError("transcript JSON must be a list of segment objects")
    segments: list[Segment] = []
    for n, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(
                f"JSON item {n}: expected an object, got {type(item).__name__}")
        times = []
        for key in ("start", "end"):
            value = item.get(key)
            if value is None:
                raise ValueError(f"JSON item {n}: missing {key!r}")
            try:
                times.append(float(value))
            except (TypeError, ValueError):
                raise ValueError(
                    f"JSON item {n}: {key!r} is not a number: {value!r}"
                ) from None
        segments.append(Segment(
            start=times[0], end=times[1],
            speaker=item.get("speaker"),
            text=(item.get("text") or "").strip(),
        ))
    return segments


def _parse_dialogue_lines(text: str, strict: bool) -> list[Segment]:
    turns: list[list] = []
    for raw_line in _normalise(text).strip().split('\n'):
        line = raw_line.strip()
        if not line:
            continue
        if strict:
            m = _DIALOGUE_LINE_STRICT_RE.match(line)
            if m:
                speaker, body = m.group("speaker").strip(), m.group("text").strip()
            else:
                speaker, body = None, line
        else:
            if ':' not in line:
                if turns:
                    turns[-1][1] = (turns[-1][1] + " " + line).strip()
                else:
                    turns.append([None, line])
                continue
            head, body = line.split(':', 1)
            speaker, body = head.strip(), body.strip()
        turns.append([speaker, body])
    segments: list[Segment] = []
    t = 0.0
    for speaker, body in turns:
        duration = max(1.0, len(body.split()) / 2.5)
        segments.append(Segment(t, t + duration, body, speaker))
        t += duration
    return segments


def parse_dialogue(text: str) -> list[Segment]:
    return _parse_dialogue_lines(text, strict=False)


def parse_dialogue_strict(text: str) -> list[Segment]:
    return _parse_dialogue_lines(text, strict=True)


def parse_plain(text: str) -> list[Segment]:
    segments: list[Segment] = []
    t = 0.0
    for raw_line in _normalise(text).strip().split('\n'):
        line = raw_line.strip()
        if not line:
            continue
        duration = max(1.0, len(line.split()) / 2.5)
        segments.append(Segment(t, t + duration, line, None))
        t += duration
    return segments


def write_txt(segments: list[Segment]) -> str:
    lines = []
    for seg in segments:
        speaker = SPEAKER_TAG_FMT.format(seg.speaker) if seg.speaker else ""
        ts = (f"[{format_timestamp(seg.start)}{CUE_ARROW}"
              f"{format_timestamp(seg.end)}]")
        lines.append(f"{ts} {speaker} {seg.text}")
    return '\n'.join(lines)


def write_srt(segments: list[Segment]) -> str:
    blocks = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp(seg.start).replace('.', ',')
        end = format_timestamp(seg.end).replace('.', ',')
        speaker = SPEAKER_TAG_FMT.format(seg.speaker) + " " if seg.speaker else ""
        blocks.append(f"{i}\n{start}{CUE_ARROW}{end}\n{speaker}{seg.text}")
    return SRT_BLOCK_SEP.join(blocks) + "\n" if blocks else ""


def write_vtt(segments: list[Segment]) -> str:
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(segments, 1):
        speaker = VTT_VOICE_FMT.format(seg.speaker) if seg.speaker else ""
        lines.extend([
            str(i),
            f"{format_timestamp(seg.start)}{CUE_ARROW}{format_timestamp(seg.end)}",
            f"{speaker}{seg.text}",
            "",
        ])
    return "\n".join(lines)


def write_json(segments: list[Segment]) -> str:
    return json.dumps(
        [{"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}
         for s in segments],
        indent=2, ensure_ascii=False)


def write_dialogue(segments: list[Segment]) -> str:
    return "\n".join(
        f"{seg.speaker or 'UNKNOWN'}: {seg.text}" for seg in segments)


def load_transcript(path: Path | str) -> tuple[list[Segment], str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    ext = p.suffix.lower()
    text = p.read_text(encoding="utf-8-sig")

    if ext == ".txt":
        segments = parse_txt(text)
        if segments:
            return segments, "txt"
        return parse_plain(text), "txt"
    if ext == ".srt":
        return parse_srt(text), "srt"
    if ext == ".vtt":
        return parse_vtt(text), "vtt"
    if ext == ".json":
        return parse_json(text), "json"
    if ext in (".dialogue", ".dialog"):
        return parse_dialogue(text), "dialogue"

    segments = parse_dialogue_strict(text)
    if segments:
        return segments, "dialogue"
    return parse_plain(text), "plain"


def save_transcript(segments: list[Segment], path: Path | str, fmt: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt in ("txt", "dialogue", "plain"):
        p.write_text(write_txt(segments), encoding="utf-8")
    elif fmt == "srt":
        p.write_text(write_srt(segments), encoding="utf-8")
    elif fmt == "vtt":
        p.write_text(write_vtt(segments), encoding="utf-8")
    elif fmt == "json":
        p.write_text(write_json(segments), encoding="utf-8")
    else:
        raise ValueError(
            f"Unsupported format: {fmt!r}. Use 'txt', 'srt', 'vtt', or 'json'.")


def _assign_word_speaker(w_start: float, w_end: float,
                         coalesced: list[dict]) -> int:
    best_i, best_ovl = 0, 0.0
    nearest_i, nearest_d = 0, None
    for i, ovl in enumerate(coalesced):
        overlap = min(ovl["end"], w_end) - max(ovl["start"], w_start)
        if overlap > best_ovl:
            best_i, best_ovl = i, overlap
        dist = max(ovl["start"] - w_end, w_start - ovl["end"], 0.0)
        if nearest_d is None or dist < nearest_d:
            nearest_i, nearest_d = i, dist
    return best_i if best_ovl > 0.0 else nearest_i


def _words_usable(seg: Segment) -> bool:
    prev_start = None
    for w_start, w_end, _w in seg.words:
        if w_end < w_start or (prev_start is not None and w_start < prev_start):
            return False
        prev_start = w_start
    spelled = "".join("".join(w for _s, _e, w in seg.words).split())
    return spelled == "".join(seg.text.split())


def _split_by_words(seg: Segment, coalesced: list[dict]) -> list[Segment]:
    out: list[Segment] = []
    cur_speaker: Optional[str] = None
    cur_words: list[tuple[float, float, str]] = []

    def _clamp(t: float) -> float:
        return min(max(t, seg.start), seg.end)

    def _flush() -> None:
        if cur_words:
            start = _clamp(cur_words[0][0])
            out.append(Segment(
                start=round(start, 3),
                end=round(max(start, _clamp(cur_words[-1][1])), 3),
                text="".join(w for _s, _e, w in cur_words).strip(),
                speaker=cur_speaker,
            ))

    for w_start, w_end, wtext in seg.words:
        speaker = coalesced[
            _assign_word_speaker(w_start, w_end, coalesced)]["speaker"] or "UNKNOWN"
        if speaker != cur_speaker:
            _flush()
            cur_words = []
            cur_speaker = speaker
        cur_words.append((w_start, w_end, wtext))
    _flush()
    return out


def merge_transcription_with_diarization(
    asr_segments: list[Segment],
    diar_turns: list[dict],
) -> list[Segment]:
    if not diar_turns:
        return asr_segments

    SAME_SPEAKER_GAP_S = 0.5

    merged: list[Segment] = []
    for seg in asr_segments:
        overlaps: list[dict] = []
        for turn in diar_turns:
            ovl_start = max(seg.start, turn["start"])
            ovl_end   = min(seg.end,   turn["end"])
            if ovl_end > ovl_start:
                overlaps.append({
                    "start":    ovl_start,
                    "end":      ovl_end,
                    "speaker":  turn["speaker"],
                    "duration": ovl_end - ovl_start,
                })

        if not overlaps:
            merged.append(Segment(start=seg.start, end=seg.end,
                                  text=seg.text, speaker="UNKNOWN"))
            continue

        overlaps.sort(key=lambda o: o["start"])
        coalesced: list[dict] = [overlaps[0]]
        for o in overlaps[1:]:
            last = coalesced[-1]
            if (o["speaker"] == last["speaker"]
                    and o["start"] - last["end"] <= SAME_SPEAKER_GAP_S):
                last["end"]      = max(last["end"], o["end"])
                last["duration"] = last["end"] - last["start"]
            else:
                coalesced.append(o)

        if len(coalesced) == 1:
            merged.append(Segment(
                start=seg.start, end=seg.end,
                text=seg.text, speaker=coalesced[0]["speaker"],
            ))
            continue

        if seg.words and _words_usable(seg):
            merged.extend(_split_by_words(seg, coalesced))
            continue

        words = seg.text.split()
        n_words = len(words)
        if n_words == 0:
            continue

        total_dur = sum(o["duration"] for o in coalesced)
        if total_dur <= 0:
            dom = max(coalesced, key=lambda o: o["duration"])
            merged.append(Segment(start=seg.start, end=seg.end,
                                  text=seg.text, speaker=dom["speaker"]))
            continue

        running = 0.0
        cursor = 0
        for i, ovl in enumerate(coalesced):
            if i == len(coalesced) - 1:
                target_cum = n_words
            else:
                running += (ovl["duration"] / total_dur) * n_words
                target_cum = int(round(running))
                target_cum = min(max(target_cum, cursor), n_words)
            n_take = target_cum - cursor
            if n_take <= 0:
                continue
            sub_text = " ".join(words[cursor:cursor + n_take])
            merged.append(Segment(
                start=round(ovl["start"], 3),
                end=round(ovl["end"],   3),
                text=sub_text,
                speaker=ovl["speaker"],
            ))
            cursor += n_take

    return merged

from pathlib import Path
from typing import Optional

import engine_bridge

engine_bridge.ensure_path()
import transcript_formats as _tf  # noqa: E402  (engine_bridge put it on sys.path)

from transcript_formats import Segment  # noqa: F401,E402  (re-export)


SPEAKER_TAG_PREFIX = "SPEAKER_"


def format_timestamp(seconds: float) -> str:
    return _tf.format_timestamp(seconds)

def format_timestamp_short(seconds: float) -> str:
    h = int(seconds // _SEC_PER_HOUR)
    m = int((seconds % _SEC_PER_HOUR) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

_SEC_PER_HOUR = 3600

timestamp_to_seconds = _tf.timestamp_to_seconds

JSON_KEY_START  = "start"
JSON_KEY_END    = "end"
JSON_KEY_SPEAKER = "speaker"
JSON_KEY_TEXT   = "text"

DIALOGUE_SEP = ": "


def parse_txt(text: str) -> list[Segment]:
    return _tf.parse_txt(text)


def parse_json(text: str) -> list[Segment]:
    return _tf.parse_json(text)


def parse_srt(text: str) -> list[Segment]:
    return _tf.parse_srt(text)


def parse_vtt(text: str) -> list[Segment]:
    return _tf.parse_vtt(text)


def parse_dialogue(text: str) -> list[Segment]:
    return _tf.parse_dialogue(text)


def write_txt(segments: list[Segment]) -> str:
    return _tf.write_txt(segments)


def write_json(segments: list[Segment]) -> str:
    return _tf.write_json(segments)


def write_srt(segments: list[Segment]) -> str:
    return _tf.write_srt(segments)


def write_vtt(segments: list[Segment]) -> str:
    return _tf.write_vtt(segments)

UNKNOWN_SPEAKER = "UNKNOWN"


def _speaker_label(seg: Segment, *, fallback: str = "Unknown",
                   replace: tuple[str, str] | None = None,
                   upper: bool = False) -> str:
    speaker = seg.speaker or fallback
    if replace:
        speaker = speaker.replace(*replace)
    return speaker.upper() if upper else speaker


def write_dialogue(segments: list[Segment]) -> str:
    return _tf.write_dialogue(segments)


def _mmss(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def write_live(segments: list[Segment], *, timestamps: bool = True,
               speakers: bool = True) -> str:
    lines = []
    for seg in segments:
        ts = f"[{_mmss(seg.start)}] " if timestamps else ""
        spk = f"[{seg.speaker}] " if (speakers and seg.speaker) else ""
        lines.append(f"{ts}{spk}{seg.text}".rstrip())
    return "\n".join(lines)


def segments_preview(segments: list[Segment], limit: int | None = None) -> str:
    if limit is not None:
        segments = segments[:limit]
    return "\n".join(
        f"[{seg.speaker}] {seg.text}" if seg.speaker else seg.text
        for seg in segments
    )


def speaker_names(segments: list[Segment]) -> list[str]:
    return sorted({seg.speaker for seg in segments if seg.speaker})


def word_count(segments: list[Segment]) -> int:
    return sum(len(seg.text.split()) for seg in segments)


TXT_FORMAT = "txt"
JSON_FORMAT = "json"
SRT_FORMAT = "srt"
VTT_FORMAT = "vtt"
DIALOGUE_FORMAT = "dialogue"
DIALOGUE_ALIAS = "dialog"
LATEX_FORMAT_PREFIX = "latex_"
PLAIN_FORMAT = "plain"
MD_FORMAT_PREFIX = "md_"

PARSERS = {
    TXT_FORMAT: parse_txt,
    JSON_FORMAT: parse_json,
    SRT_FORMAT: parse_srt,
    VTT_FORMAT: parse_vtt,
    DIALOGUE_FORMAT: parse_dialogue,
    DIALOGUE_ALIAS: parse_dialogue,
}

INPUT_FORMATS: list[str] = [TXT_FORMAT, JSON_FORMAT, SRT_FORMAT, VTT_FORMAT, DIALOGUE_FORMAT]
INPUT_EXTENSIONS: list[str] = [f".{fmt}" for fmt in INPUT_FORMATS]

def input_format_list(*, sep: str = ", ") -> str:
    return sep.join(INPUT_EXTENSIONS)

INPUT_UPLOAD_SUFFIXES: list[str] = list(PARSERS)

def input_suffixes(fmt: str) -> list[str]:
    aliases = {DIALOGUE_FORMAT: [f".{DIALOGUE_ALIAS}"]}
    return [f".{fmt}", *aliases.get(fmt, [])]

OUTPUT_EXTENSIONS: list[str] = [f".{TXT_FORMAT}", f".{SRT_FORMAT}", f".{VTT_FORMAT}", f".{JSON_FORMAT}"]

PRIMARY_OUTPUT_EXT = ".json"
DEFAULT_OUTPUT_EXT = OUTPUT_EXTENSIONS[0]


def canonical_input_format(src: str | Path) -> Optional[str]:
    suffix = Path(src).suffix.lstrip('.').lower() or src.lstrip('.').lower()
    canon = {DIALOGUE_ALIAS: DIALOGUE_FORMAT}.get(suffix, suffix)
    return canon if canon in PARSERS else None

WRITERS = {
    TXT_FORMAT: write_txt,
    JSON_FORMAT: write_json,
    SRT_FORMAT: write_srt,
    VTT_FORMAT: write_vtt,
    DIALOGUE_FORMAT: write_dialogue,
    DIALOGUE_ALIAS: write_dialogue,
}

try:
    from format_variants import VARIANT_WRITERS  # noqa: E402
    WRITERS.update(VARIANT_WRITERS)
except ImportError:
    pass


def format_extension(fmt: str) -> str:
    if fmt in (JSON_FORMAT, SRT_FORMAT, VTT_FORMAT):
        return fmt
    if fmt.startswith(MD_FORMAT_PREFIX):
        return 'md'
    if fmt.startswith(LATEX_FORMAT_PREFIX):
        return 'tex'
    return TXT_FORMAT

MD_MIME = 'text/markdown'
WAV_MIME = 'audio/wav'

def format_mime(fmt: str) -> str:
    if fmt == JSON_FORMAT:
        return 'application/json'
    if fmt.startswith(MD_FORMAT_PREFIX):
        return MD_MIME
    if fmt == VTT_FORMAT:
        return 'text/vtt'
    return 'text/plain'


def loads(text: str, fmt: str) -> list[Segment]:
    parser = PARSERS.get(fmt)
    if parser is None:
        raise ValueError(f"Unknown input format: {fmt}")
    return parser(text)


def dumps(segments: list[Segment], fmt: str) -> str:
    writer = WRITERS.get(fmt)
    if writer is None:
        raise ValueError(f"Unknown output format: {fmt}")
    return writer(segments)


def convert_format(
    input_text: str,
    input_format: str,
    output_format: str,
) -> str:
    segments = loads(input_text, input_format)

    if not segments and input_text.strip():
        raise ValueError(
            f"No segments could be parsed from the input as {input_format!r}. "
            "Check that the input format selection matches the file contents."
        )

    return dumps(segments, output_format)


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    input_format: Optional[str] = None,
    output_format: Optional[str] = None,
) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_format is None:
        input_format = (canonical_input_format(input_path)
                        or input_path.suffix.lstrip('.').lower())
    if output_format is None:
        output_format = output_path.suffix.lstrip('.').lower()

    input_text = input_path.read_text(encoding='utf-8')

    output_text = convert_format(input_text, input_format, output_format)

    output_path.write_text(output_text, encoding='utf-8')


def fan_out(
    json_path: str | Path,
    stem: str | Path,
    formats: list[str],
    *,
    on_error=None,
) -> list[Path]:
    json_path = Path(json_path)
    stem = Path(stem)
    created: list[Path] = []
    failed = not formats
    for fmt in formats:
        if fmt == PRIMARY_OUTPUT_EXT:
            created.append(json_path)
            continue
        out_path = Path(f"{stem}{fmt}")
        try:
            convert_file(json_path, out_path, JSON_FORMAT, fmt.lstrip("."))
            created.append(out_path)
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            failed = True
            if on_error is not None:
                on_error(fmt, exc)
    if PRIMARY_OUTPUT_EXT not in formats and not failed and json_path.exists():
        json_path.unlink()
    return created

from __future__ import annotations

from typing import Iterator

from format_converter import (
    DIALOGUE_FORMAT,
    JSON_FORMAT,
    SRT_FORMAT,
    SPEAKER_TAG_PREFIX,
    WRITERS,
    Segment,
    TXT_FORMAT,
    VTT_FORMAT,
    UNKNOWN_SPEAKER,
    _speaker_label,
    format_timestamp,
    format_timestamp_short,
    speaker_names,
)

SAMPLE_SEGMENTS = [
    Segment(start=12.34, end=15.67, speaker=f"{SPEAKER_TAG_PREFIX}00", text="Hello everyone, welcome to today's meeting."),
    Segment(start=15.67, end=18.23, speaker=f"{SPEAKER_TAG_PREFIX}01", text="Thanks for having me. How are you doing?"),
    Segment(start=18.23, end=21.45, speaker=f"{SPEAKER_TAG_PREFIX}00", text="I'm doing great, thanks for asking!"),
    Segment(start=21.45, end=25.12, speaker=f"{SPEAKER_TAG_PREFIX}02", text="Shall we get started with the agenda?"),
]


def _speaker_turns(segments: list[Segment]) -> Iterator[tuple[Segment, list[str]]]:
    current = object()
    turn_seg = None
    texts: list[str] = []
    for seg in segments:
        if seg.speaker != current:
            if texts:
                yield turn_seg, texts
            current = seg.speaker
            turn_seg = seg
            texts = []
        texts.append(seg.text)
    if texts:
        yield turn_seg, texts

def _interview_roles(segments: list[Segment]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for seg in segments:
        speaker = _speaker_label(seg, fallback=UNKNOWN_SPEAKER)
        if speaker not in roles:
            n = len(roles) + 1
            roles[speaker] = "Interviewer" if n == 1 else f"Participant {n - 1}"
    return roles

def write_dialogue_clean(segments: list[Segment]) -> str:
    lines = []
    for seg, texts in _speaker_turns(segments):
        speaker_name = _speaker_label(seg)
        lines.append(f"\n{speaker_name}:")
        for text in texts:
            lines.append(f"  {text}")
    return '\n'.join(lines).strip()


def write_interview(segments: list[Segment]) -> str:
    lines = []
    roles = _interview_roles(segments)
    for seg in segments:
        speaker = _speaker_label(seg, fallback=UNKNOWN_SPEAKER)
        lines.append(f"{roles[speaker]}: {seg.text}")

    return '\n\n'.join(lines)


def write_screenplay(segments: list[Segment]) -> str:
    lines = []
    for seg in segments:
        speaker = _speaker_label(seg, fallback=UNKNOWN_SPEAKER,
                                 replace=(SPEAKER_TAG_PREFIX, "CHARACTER "))
        lines.append(f"{speaker}")
        lines.append(f"    {seg.text}")
        lines.append("")
    return '\n'.join(lines)


def write_chat(segments: list[Segment]) -> str:
    return write_dialogue_timestamped(segments)


def write_timestamped_paragraphs(segments: list[Segment]) -> str:
    lines = []
    for seg, texts in _speaker_turns(segments):
        speaker_name = _speaker_label(seg)
        time_str = format_timestamp(seg.start)
        lines.append(f"\n[{time_str}] {speaker_name}:")
        lines.extend(texts)

    return '\n'.join(lines).strip()


MD_HEADER = "# Transcript\n"
MD_HEADER_INTERVIEW = "# Interview Transcript\n"

def write_md_simple(segments: list[Segment]) -> str:
    lines = [MD_HEADER]
    for seg in segments:
        speaker = _speaker_label(seg)
        lines.append(f"**{speaker}:** {seg.text}\n")
    return '\n'.join(lines)


def write_md_headers(segments: list[Segment]) -> str:
    lines = [MD_HEADER]
    for i, seg in enumerate(segments, 1):
        speaker = _speaker_label(seg)
        time_str = format_timestamp(seg.start)
        lines.append(f"## {speaker} ({time_str})\n")
        lines.append(f"{seg.text}\n")
    return '\n'.join(lines)


def write_md_blockquotes(segments: list[Segment]) -> str:
    lines = [MD_HEADER]
    for seg in segments:
        speaker = _speaker_label(seg)
        lines.append(f"### {speaker}\n")
        lines.append(f"> {seg.text}\n")
    return '\n'.join(lines)


def write_md_table(segments: list[Segment]) -> str:
    lines = [
        MD_HEADER,
        "| Time | Speaker | Text |",
        "|------|---------|------|"
    ]
    for seg in segments:
        time_str = format_timestamp_short(seg.start)
        speaker = _speaker_label(seg)
        text = seg.text.replace('|', '\\|')
        lines.append(f"| {time_str} | {speaker} | {text} |")
    return '\n'.join(lines)


def write_md_collapsed(segments: list[Segment]) -> str:
    lines = [MD_HEADER]
    speakers = {}

    for seg in segments:
        speaker = _speaker_label(seg)
        if speaker not in speakers:
            speakers[speaker] = []
        speakers[speaker].append(seg)

    for speaker, segs in speakers.items():
        lines.append("<details>")
        lines.append(f"<summary>{speaker} ({len(segs)} turns)</summary>\n")
        for seg in segs:
            time_str = format_timestamp(seg.start)
            lines.append(f"- **{time_str}**: {seg.text}")
        lines.append("</details>\n")

    return '\n'.join(lines)


def write_md_timeline(segments: list[Segment]) -> str:
    lines = ["# Transcript Timeline\n"]
    for seg in segments:
        time_str = format_timestamp(seg.start)
        speaker = _speaker_label(seg)
        lines.append(f"**{time_str}** — *{speaker}*  ")
        lines.append(f"{seg.text}\n")
    return '\n'.join(lines)


def write_md_interview(segments: list[Segment]) -> str:
    lines = [MD_HEADER_INTERVIEW]
    roles = _interview_roles(segments)
    for seg in segments:
        speaker = _speaker_label(seg, fallback=UNKNOWN_SPEAKER)
        lines.append(f"**{roles[speaker]}**: {seg.text}\n")

    return '\n'.join(lines)


def write_meeting_minutes(segments: list[Segment]) -> str:
    lines = [
        "# Meeting Minutes\n",
        "## Attendees\n"
    ]

    speakers = speaker_names(segments)
    for speaker in speakers:
        lines.append(f"- {speaker}")

    lines.append("\n## Discussion\n")

    for seg, texts in _speaker_turns(segments):
        speaker_name = _speaker_label(seg)
        lines.append(f"\n### {speaker_name}\n")
        for text in texts:
            lines.append(f"- {text}")

    return '\n'.join(lines)


def write_narrative(segments: list[Segment]) -> str:
    lines = []
    for seg, texts in _speaker_turns(segments):
        speaker_name = _speaker_label(seg)
        lines.append(f'\n{speaker_name} said, "{texts[0]}"')
        for text in texts[1:]:
            lines.append(f'"{text}"')

    return ' '.join(lines).strip()


def write_script_simple(segments: list[Segment]) -> str:
    lines = []
    for seg in segments:
        speaker = _speaker_label(seg, fallback=UNKNOWN_SPEAKER,
                                 replace=(SPEAKER_TAG_PREFIX, ""), upper=True)
        lines.append(f"{speaker}: {seg.text}\n")
    return '\n'.join(lines)


def write_dialogue_timestamped(segments: list[Segment]) -> str:
    lines = []
    for seg in segments:
        time_str = format_timestamp_short(seg.start)
        speaker = _speaker_label(seg)
        lines.append(f"[{time_str}] {speaker}: {seg.text}")
    return '\n'.join(lines)

def write_md_dialogue_timestamped(segments: list[Segment]) -> str:
    lines = []
    for seg in segments:
        time_str = format_timestamp_short(seg.start)
        speaker = _speaker_label(seg)
        lines.append(f"**[{time_str}] {speaker}:** {seg.text}")
    return '\n'.join(lines)


def write_md_timestamped_paragraphs(segments: list[Segment]) -> str:
    lines = []
    for seg, texts in _speaker_turns(segments):
        speaker_name = _speaker_label(seg)
        time_str = format_timestamp_short(seg.start)
        lines.append(f"**[{time_str}] {speaker_name}:**")
        lines.append(' '.join(texts) + '\n')

    return '\n'.join(lines).strip()


def _latex_escape(text: str) -> str:
    replacements = [
        ('\\', r'\textbackslash{}'),
        ('&', r'\&'),
        ('%', r'\%'),
        ('$', r'\$'),
        ('#', r'\#'),
        ('{', r'\{'),
        ('}', r'\}'),
        ('~', r'\textasciitilde{}'),
        ('^', r'\textasciicircum{}'),
        ('_', r'\_'),
    ]
    for char, escaped in replacements:
        text = text.replace(char, escaped)
    return text


def write_latex_timestamped_paragraphs(segments: list[Segment]) -> str:
    body = []
    for seg, texts in _speaker_turns(segments):
        speaker_name = _latex_escape(_speaker_label(seg))
        time_str = format_timestamp_short(seg.start)
        body.append(f"\\textbf{{[{time_str}] {speaker_name}:}}\\newline")
        body.append(_latex_escape(' '.join(texts)) + '\n')

    preamble = [
        r'\documentclass[12pt]{article}',
        r'\usepackage[utf8]{inputenc}',
        r'\usepackage[T1]{fontenc}',
        r'\usepackage[margin=1in]{geometry}',
        r'\usepackage{parskip}',
        r'\setlength{\parindent}{0pt}',
        r'',
        r'\begin{document}',
        r'',
    ]
    closing = [r'', r'\end{document}']

    return '\n'.join(preamble + body + closing)

DIALOGUE_CLEAN_FORMAT = "dialogue_clean"
INTERVIEW_FORMAT = "interview"
SCREENPLAY_FORMAT = "screenplay"
CHAT_FORMAT = "chat"
TIMESTAMPED_PARAGRAPHS_FORMAT = "timestamped_paragraphs"
MEETING_MINUTES_FORMAT = "meeting_minutes"
NARRATIVE_FORMAT = "narrative"
SCRIPT_SIMPLE_FORMAT = "script_simple"
DIALOGUE_TIMESTAMPED_FORMAT = "dialogue_timestamped"
MD_SIMPLE_FORMAT = "md_simple"
MD_HEADERS_FORMAT = "md_headers"
MD_BLOCKQUOTES_FORMAT = "md_blockquotes"
MD_TABLE_FORMAT = "md_table"
MD_COLLAPSED_FORMAT = "md_collapsed"
MD_TIMELINE_FORMAT = "md_timeline"
MD_INTERVIEW_FORMAT = "md_interview"
MD_DIALOGUE_TIMESTAMPED_FORMAT = "md_dialogue_timestamped"
MD_TIMESTAMPED_PARAGRAPHS_FORMAT = "md_timestamped_paragraphs"
LATEX_TIMESTAMPED_PARAGRAPHS_FORMAT = "latex_timestamped_paragraphs"


VARIANT_WRITERS = {
    DIALOGUE_CLEAN_FORMAT: write_dialogue_clean,
    INTERVIEW_FORMAT: write_interview,
    SCREENPLAY_FORMAT: write_screenplay,
    CHAT_FORMAT: write_chat,
    TIMESTAMPED_PARAGRAPHS_FORMAT: write_timestamped_paragraphs,
    MEETING_MINUTES_FORMAT: write_meeting_minutes,
    NARRATIVE_FORMAT: write_narrative,
    SCRIPT_SIMPLE_FORMAT: write_script_simple,
    DIALOGUE_TIMESTAMPED_FORMAT: write_dialogue_timestamped,

    MD_SIMPLE_FORMAT: write_md_simple,
    MD_HEADERS_FORMAT: write_md_headers,
    MD_BLOCKQUOTES_FORMAT: write_md_blockquotes,
    MD_TABLE_FORMAT: write_md_table,
    MD_COLLAPSED_FORMAT: write_md_collapsed,
    MD_TIMELINE_FORMAT: write_md_timeline,
    MD_INTERVIEW_FORMAT: write_md_interview,
    MD_DIALOGUE_TIMESTAMPED_FORMAT: write_md_dialogue_timestamped,
    MD_TIMESTAMPED_PARAGRAPHS_FORMAT: write_md_timestamped_paragraphs,
    LATEX_TIMESTAMPED_PARAGRAPHS_FORMAT: write_latex_timestamped_paragraphs,
}

FMT_KEY_NAME = 'name'
FMT_KEY_DESCRIPTION = 'description'
FMT_KEY_CATEGORY = 'category'
FMT_KEY_HAS_TIMESTAMPS = 'has_timestamps'

FORMAT_INFO = {
    TXT_FORMAT: {
        FMT_KEY_NAME: 'TXT (Timestamped)',
        FMT_KEY_DESCRIPTION: 'Standard format with timestamps and speaker labels',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Base',
    },
    JSON_FORMAT: {
        FMT_KEY_NAME: 'JSON',
        FMT_KEY_DESCRIPTION: 'Structured format for programmatic processing',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Base',
    },
    SRT_FORMAT: {
        FMT_KEY_NAME: 'SRT (Subtitles)',
        FMT_KEY_DESCRIPTION: 'Standard subtitle format for videos',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Base',
    },
    VTT_FORMAT: {
        FMT_KEY_NAME: 'WebVTT (Subtitles)',
        FMT_KEY_DESCRIPTION: 'Web Video Text Tracks format with voice tags',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Base',
    },
    DIALOGUE_FORMAT: {
        FMT_KEY_NAME: 'Dialogue',
        FMT_KEY_DESCRIPTION: 'Clean dialogue format: SPEAKER: text',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'Base',
    },

    DIALOGUE_CLEAN_FORMAT: {
        FMT_KEY_NAME: 'Dialogue (Clean)',
        FMT_KEY_DESCRIPTION: 'Indented dialogue with speaker headers',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    INTERVIEW_FORMAT: {
        FMT_KEY_NAME: 'Interview',
        FMT_KEY_DESCRIPTION: 'Q&A style with named participants',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    SCREENPLAY_FORMAT: {
        FMT_KEY_NAME: 'Screenplay',
        FMT_KEY_DESCRIPTION: 'Movie/TV script format',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    CHAT_FORMAT: {
        FMT_KEY_NAME: 'Chat',
        FMT_KEY_DESCRIPTION: 'Messaging app style with timestamps',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    TIMESTAMPED_PARAGRAPHS_FORMAT: {
        FMT_KEY_NAME: 'Paragraphs (Timestamped)',
        FMT_KEY_DESCRIPTION: 'Paragraph format with timestamp markers',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    MEETING_MINUTES_FORMAT: {
        FMT_KEY_NAME: 'Meeting Minutes',
        FMT_KEY_DESCRIPTION: 'Formal meeting notes with attendee list',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    NARRATIVE_FORMAT: {
        FMT_KEY_NAME: 'Narrative',
        FMT_KEY_DESCRIPTION: 'Prose/story format',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    SCRIPT_SIMPLE_FORMAT: {
        FMT_KEY_NAME: 'Script (Simple)',
        FMT_KEY_DESCRIPTION: 'Simple uppercase script format',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },
    DIALOGUE_TIMESTAMPED_FORMAT: {
        FMT_KEY_NAME: 'Dialogue (Timestamped)',
        FMT_KEY_DESCRIPTION: 'Clean dialogue with start timestamp — one line per segment: [HH:MM:SS] SPEAKER: text',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'TXT Variants',
    },

    MD_SIMPLE_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Simple)',
        FMT_KEY_DESCRIPTION: 'Bold speakers with dialogue',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_HEADERS_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Headers)',
        FMT_KEY_DESCRIPTION: 'Each turn as a header with timestamp',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_BLOCKQUOTES_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Blockquotes)',
        FMT_KEY_DESCRIPTION: 'Dialogue in blockquote format',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_TABLE_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Table)',
        FMT_KEY_DESCRIPTION: 'Table with time, speaker, and text columns',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_COLLAPSED_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Collapsed)',
        FMT_KEY_DESCRIPTION: 'Collapsible sections grouped by speaker',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_TIMELINE_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Timeline)',
        FMT_KEY_DESCRIPTION: 'Timeline view with timestamps',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_INTERVIEW_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Interview)',
        FMT_KEY_DESCRIPTION: 'Interview Q&A style in markdown',
        FMT_KEY_HAS_TIMESTAMPS: False,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_DIALOGUE_TIMESTAMPED_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Dialogue Timestamped)',
        FMT_KEY_DESCRIPTION: 'Clean dialogue with start timestamp in markdown — one line per segment: **[HH:MM:SS] SPEAKER:** text',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },
    MD_TIMESTAMPED_PARAGRAPHS_FORMAT: {
        FMT_KEY_NAME: 'Markdown (Paragraphs Timestamped)',
        FMT_KEY_DESCRIPTION: 'Grouped paragraphs with bold speaker+timestamp header, same-speaker segments joined into one paragraph',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'Markdown',
    },

    LATEX_TIMESTAMPED_PARAGRAPHS_FORMAT: {
        FMT_KEY_NAME: 'LaTeX (Paragraphs Timestamped)',
        FMT_KEY_DESCRIPTION: 'Full LaTeX document — grouped paragraphs with bold speaker+timestamp header',
        FMT_KEY_HAS_TIMESTAMPS: True,
        FMT_KEY_CATEGORY: 'LaTeX',
    },
}


def get_format_sample(format_name: str) -> str:
    writer = WRITERS.get(format_name)
    if writer is None:
        return f"Unknown format: {format_name}"
    return writer(SAMPLE_SEGMENTS)


import format_converter as _fc

_fc.WRITERS.update(VARIANT_WRITERS)

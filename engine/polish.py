from __future__ import annotations

import difflib
import re
import sys
from html import escape as _html_escape
from pathlib import Path
from string import Template
from typing import Callable, Iterable, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from transcript_formats import Segment  # noqa: E402  (sys.path tweak above)
from cache_utils import (  # noqa: E402  (sys.path tweak above)
    cache_get,
    cache_key,
    cache_put,
    pipeline_cache_dir,
)
from llm_transport import (  # noqa: E402  (sys.path tweak above)
    DEFAULT_ANTHROPIC_MDL,
    DEFAULT_GEMINI_MDL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_MDL,
    LLM_DEFAULT_MODEL,
    LLM_PROVIDERS,
    OPENAI_MIN_COMPLETION_TOKENS,
    PROVIDER_ANTHROPIC,
    PROVIDER_GEMINI,
    PROVIDER_OLLAMA,
    PROVIDER_OPENAI,
    provider_chat,
)


POLISH_LEVELS = ("off", "punct", "punct+dedup", "llm")
LEVEL_OFF         = POLISH_LEVELS[0]
LEVEL_PUNCT       = POLISH_LEVELS[1]
LEVEL_PUNCT_DEDUP = POLISH_LEVELS[2]
LEVEL_LLM         = POLISH_LEVELS[3]


# INVARIANT: PROMPT_VERSION is part of the on-disk cache key. Bump it whenever
# the prompt changes meaningfully (a new instruction, different fallback rules),
# or the cache keeps serving results made from the old prompt.
PROMPT_VERSION = "2026-11-15.v3"

POLISH_TIMEOUT_S = 120

_CACHE_DIR = pipeline_cache_dir("polish")


_punct_model = None


def _get_punct_model():
    global _punct_model
    if _punct_model is None:
        try:
            from deepmultilingualpunctuation import PunctuationModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'punct' polish tier requires the optional dependency "
                "'deepmultilingualpunctuation'. Install with:\n\n"
                "    pip install deepmultilingualpunctuation\n"
            ) from exc
        _punct_model = _new_punct_model(PunctuationModel)
    return _punct_model


def _new_punct_model(cls):
    import torch
    from transformers import pipeline

    model = cls.__init__.__defaults__[0]
    obj = cls.__new__(cls)
    obj.pipe = pipeline("ner", model, device=0 if torch.cuda.is_available() else -1)
    return obj


_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?])\s+([a-z])")


def _capitalize_sentences(text: str) -> str:
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return _SENTENCE_BOUNDARY_RE.sub(
        lambda m: f"{m.group(1)} {m.group(2).upper()}",
        text,
    )


def _punct_only(text: str, language: Optional[str] = None) -> str:
    del language
    if not text or not text.strip():
        return text
    model = _get_punct_model()
    restored = model.restore_punctuation(text)
    return _capitalize_sentences(restored)


_DUP_WORD_RE = re.compile(r"\b(\w+)(\s+\1\b)+", flags=re.IGNORECASE)

_DUP_PHRASE_RE = re.compile(
    r"\b((?:\w+\s+){1,4}\w+)\s+(?:and\s+|or\s+|but\s+)?\1\b",
    flags=re.IGNORECASE,
)


def _dedup(text: str) -> str:
    if not text:
        return text
    for _ in range(2):
        text = _DUP_PHRASE_RE.sub(r"\1", text)
        text = _DUP_WORD_RE.sub(r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


_LLM_SYSTEM = (
    "You are a transcript cleaner. The input is one segment of an automatic "
    "speech recognition transcript. It may be lowercase, lack punctuation, "
    "contain back-to-back word or phrase repetitions, or have filler words "
    "(\"um\", \"uh\", \"like\", \"you know\").\n\n"
    "Output the SAME content with these MINIMAL edits:\n"
    "  1. Add proper capitalization and punctuation (periods, commas, "
    "question marks).\n"
    "  2. Remove obvious back-to-back word or phrase repetitions caused by "
    "ASR errors.\n"
    "  3. Remove filler words ONLY when they are clearly fillers (not when "
    "they carry meaning).\n\n"
    "You MUST NOT:\n"
    "  - Paraphrase, rewrite for style, or summarize.\n"
    "  - Add or remove information.\n"
    "  - Translate to any other language.\n"
    "  - Change proper nouns, numbers, or technical terms.\n\n"
    "Output ONLY the cleaned text. Do not add quotes, explanations, "
    "or any prefix/suffix."
)


def _llm_user_prompt(text: str, language: Optional[str]) -> str:
    lang_hint = f" (language: {language})" if language else ""
    return f"Input{lang_hint}:\n{text}\n\nCleaned output:"


def _llm_clean(
    text: str,
    provider: str,
    model: Optional[str],
    language: Optional[str],
    api_key: Optional[str] = None,
) -> str:
    return provider_chat(
        provider=provider,
        system=_LLM_SYSTEM,
        user=_llm_user_prompt(text, language),
        model=model,
        api_key=api_key,
        max_tokens=1024,
        temperature=0.1,
        timeout=POLISH_TIMEOUT_S,
    )


def _polish_cache_key(
    text: str,
    level: str,
    provider: str,
    model: Optional[str],
    language: Optional[str],
) -> str:
    llm = level == LEVEL_LLM
    return cache_key(
        PROMPT_VERSION,
        text=text,
        level=level,
        provider=provider if llm else "n/a",
        model=(model or LLM_DEFAULT_MODEL.get(provider, "n/a")) if llm else "n/a",
        language=language,
    )


def _polish_one(
    text: str,
    key: str,
    *,
    level: str,
    provider: str,
    model: Optional[str],
    language: Optional[str],
    use_cache: bool,
    api_key: Optional[str],
) -> tuple[str, bool]:
    if level not in POLISH_LEVELS:
        raise ValueError(f"Unknown polish level: {level!r}. Choose one of {POLISH_LEVELS}.")
    if level == LEVEL_OFF or not text or not text.strip():
        return text, False

    if use_cache:
        cached = cache_get(_CACHE_DIR, key)
        if cached is not None:
            return cached, True

    try:
        out = _punct_only(text, language)
    except Exception as e:  # noqa: BLE001  (keep transcript intact)
        print(f"[polish] punct failed ({type(e).__name__}: {e}); using raw text",
              file=sys.stderr)
        out = text

    if level in (LEVEL_PUNCT_DEDUP, LEVEL_LLM):
        try:
            out = _dedup(out)
        except Exception as e:  # noqa: BLE001
            print(f"[polish] dedup failed ({type(e).__name__}: {e}); skipping",
                  file=sys.stderr)

    if level == LEVEL_LLM:
        try:
            cleaned = _llm_clean(out, provider=provider, model=model,
                                 language=language, api_key=api_key)
        except Exception as e:  # noqa: BLE001
            print(f"[polish] llm failed ({type(e).__name__}: {e}); using punct+dedup result",
                  file=sys.stderr)
            return out, False
        if not cleaned.strip():
            print("[polish] llm returned an empty reply; using punct+dedup result",
                  file=sys.stderr)
            return out, False
        out = cleaned

    cache_put(_CACHE_DIR, key, out)
    return out, False


def polish_text(
    text: str,
    *,
    level: str,
    provider: str = PROVIDER_OLLAMA,
    model: Optional[str] = None,
    language: Optional[str] = None,
    use_cache: bool = True,
    api_key: Optional[str] = None,
) -> str:
    key = _polish_cache_key(text, level, provider, model, language)
    out, _from_cache = _polish_one(
        text, key,
        level=level, provider=provider, model=model, language=language,
        use_cache=use_cache, api_key=api_key,
    )
    return out


def polish_segments(
    segments: Iterable[Segment],
    *,
    level: str,
    provider: str = PROVIDER_OLLAMA,
    model: Optional[str] = None,
    language: Optional[str] = None,
    use_cache: bool = True,
    api_key: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, int], None]] = None,
) -> list[Segment]:
    seg_list = list(segments)
    total = len(seg_list)
    if level == LEVEL_OFF or total == 0:
        if progress_cb:
            progress_cb(total, total, 0)
        return seg_list

    cache_hits = 0
    polished: list[Segment] = []
    for i, seg in enumerate(seg_list, start=1):
        new_text, from_cache = _polish_one(
            seg.text,
            _polish_cache_key(seg.text, level, provider, model, language),
            level=level,
            provider=provider,
            model=model,
            language=language,
            use_cache=use_cache,
            api_key=api_key,
        )
        if from_cache:
            cache_hits += 1
        polished.append(Segment(
            start=seg.start,
            end=seg.end,
            text=new_text,
            speaker=seg.speaker,
        ))
        if progress_cb:
            progress_cb(i, total, cache_hits)
    return polished


from transcript_formats import load_transcript, save_transcript  # noqa: E402  (sys.path holds the engine dir)

_REEXPORTED = (
    load_transcript, save_transcript,
    DEFAULT_ANTHROPIC_MDL, DEFAULT_GEMINI_MDL, DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MDL, LLM_PROVIDERS, OPENAI_MIN_COMPLETION_TOKENS,
    PROVIDER_ANTHROPIC, PROVIDER_GEMINI, PROVIDER_OLLAMA, PROVIDER_OPENAI,
)


def list_ollama_models(url: Optional[str] = None) -> list[str]:
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(
            base_url=f"{(url or DEFAULT_OLLAMA_URL).rstrip('/')}/v1",
            api_key="ollama",
            timeout=2,
            max_retries=0,
        )
        return sorted(m.id for m in client.models.list())
    except Exception:
        return []


CLASS_POLISH_DIFF = "polish-diff"
CLASS_DIFF_INS = "diff-ins"
CLASS_DIFF_DEL = "diff-del"
CLASS_DIFF_EQ = "diff-eq"
CLASS_POLISH_SEGMENT_HEADER = "polish-segment-header"
CLASS_POLISH_MODEL_LABEL = "polish-model-label"

DIFF_CSS = Template("""
<style>
.$polish_diff {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.92em;
    line-height: 1.55;
    white-space: pre-wrap;
    word-wrap: break-word;
}
.$polish_diff .$diff_ins {
    background: rgba(46, 160, 67, 0.28);
    border-radius: 2px;
    padding: 0 1px;
}
.$polish_diff .$diff_del {
    background: rgba(248, 81, 73, 0.28);
    border-radius: 2px;
    padding: 0 1px;
    text-decoration: line-through;
    text-decoration-color: rgba(248, 81, 73, 0.9);
}
.$polish_diff .$diff_eq { opacity: 0.85; }
.$segment_header {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.82em;
    opacity: 0.7;
    margin-top: 0.4em;
    margin-bottom: 0.15em;
}
.$model_label {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78em;
    font-weight: 600;
    opacity: 0.85;
    margin-top: 0.25em;
}
</style>
""").substitute(polish_diff=CLASS_POLISH_DIFF, diff_ins=CLASS_DIFF_INS,
                diff_del=CLASS_DIFF_DEL, diff_eq=CLASS_DIFF_EQ,
                segment_header=CLASS_POLISH_SEGMENT_HEADER,
                model_label=CLASS_POLISH_MODEL_LABEL).strip()


def char_diff_html(original: str, polished: str) -> str:
    if not original and not polished:
        return ""
    sm = difflib.SequenceMatcher(a=original, b=polished, autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(f'<span class="{CLASS_DIFF_EQ}">{_html_escape(polished[j1:j2])}</span>')
        elif tag == "delete":
            parts.append(f'<span class="{CLASS_DIFF_DEL}">{_html_escape(original[i1:i2])}</span>')
        elif tag == "insert":
            parts.append(f'<span class="{CLASS_DIFF_INS}">{_html_escape(polished[j1:j2])}</span>')
        elif tag == "replace":
            parts.append(f'<span class="{CLASS_DIFF_DEL}">{_html_escape(original[i1:i2])}</span>')
            parts.append(f'<span class="{CLASS_DIFF_INS}">{_html_escape(polished[j1:j2])}</span>')
    return f'<span class="{CLASS_POLISH_DIFF}">{"".join(parts)}</span>'

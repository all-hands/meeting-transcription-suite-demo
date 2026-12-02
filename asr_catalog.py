from __future__ import annotations

import importlib.util

from display_formats import fmt_gb, fmt_gb_range
from model_catalog import (
    ALTERNATE_MODEL_IDS,
    default_first, CANARY_FLASH_RTFX_X, CANARY_FLASH_SHORT,
    CANARY_FLASH_VRAM_RANGE_GB, CANARY_FLASH_WER_PCT, CANARY_LANGS,
    CANARY_QWEN_RTFX_X, CANARY_QWEN_VRAM_GB, CANARY_QWEN_WER_PCT,
    CANARY_RTFX_X, CANARY_VRAM_RANGE_GB, CANARY_WER_PCT,
    CANARY_1B_NC_LICENSE, CANARY_1B_NC_RTFX_X, CANARY_1B_NC_SHORT,
    CANARY_1B_NC_VRAM_RANGE_GB, CANARY_1B_NC_WER_RANGE_PCT,
    CLI_BACKEND_CANARY, CLI_BACKEND_CANARY_QWEN, CLI_BACKEND_FW,
    CLI_BACKEND_GRANITE, CLI_BACKEND_MOONSHINE, CLI_BACKEND_PARAKEET,
    CLI_BACKEND_VOXTRAL, CLI_BACKEND_WHISPER, FW_DISTIL_RTFX_X,
    CLI_BACKENDS, CLI_BACKEND_MODULES,
    FW_DISTIL_VRAM_GB, FW_DISTIL_WER_PCT, FW_LARGE_V3_RTFX_X,
    FW_LARGE_V3_VRAM_GB, FW_LARGE_V3_WER_PCT, FW_LICENSE,
    FW_MODEL_DISTIL, FW_MODEL_DOWNLOAD_GB, FW_MODEL_LARGE_V3,
    FW_MODEL_SIZES, FW_MODEL_TURBO, FW_PKG_NAME, FW_PIP_INSTALL,
    FW_TURBO_RTFX_X, FW_TURBO_VRAM_GB, FW_TURBO_WER_PCT,
    GRANITE_2B_PLUS_MODEL, GRANITE_2B_PLUS_WER_PCT, GRANITE_8B_MODEL,
    GRANITE_8B_WER_GAIN_PCT, GRANITE_8B_WER_PCT, GRANITE_FAMILY_PREFIX,
    GRANITE_LICENSE, GRANITE_PIP_INSTALL, GRANITE_VRAM_2B_GB,
    GRANITE_VRAM_8B_GB, GRANITE_WER_PCT, MOONSHINE_LICENSE,
    MOONSHINE_PARAMS_M, MOONSHINE_PIP_INSTALL, MOONSHINE_RTFX_X,
    MOONSHINE_TINY_PARAMS_M, MOONSHINE_TINY_SHORT, MOONSHINE_VRAM_GB,
    MOONSHINE_WER_PCT,
    NEMO_LICENSE, NEMO_MIN_VERSION, NEMO_PIP_INSTALL, OW_MODEL_SIZES,
    OW_PKG_NAME, OW_PIP_INSTALL, OW_VRAM_GB, PARAKEET_LANGUAGES, PARAKEET_MODEL,
    PARAKEET_PIP_INSTALL,
    PARAKEET_RTFX_X, PARAKEET_VRAM_RANGE_GB, PARAKEET_WER_RANGE_PCT,
    VOXTRAL_LICENSE, VOXTRAL_MODEL, VOXTRAL_PIP_INSTALL, VOXTRAL_VRAM_GB,
    VOXTRAL_WER_RANGE_PCT, WHISPER_LANGUAGES, WHISPER_LICENSE,
    WHISPER_SIZE_LARGE, WHISPER_WER_RANGE_PCT, default_model_for,
    short_model_name,
)

GRANITE_DEFAULT_MODEL     = default_model_for(CLI_BACKEND_GRANITE)
CANARY_DEFAULT_MODEL      = default_model_for(CLI_BACKEND_CANARY)
CANARY_QWEN_DEFAULT_MODEL = default_model_for(CLI_BACKEND_CANARY_QWEN)
MOONSHINE_DEFAULT_MODEL   = default_model_for(CLI_BACKEND_MOONSHINE)
FW_DEFAULT_MODEL          = default_model_for(CLI_BACKEND_FW)
CANARY_FLASH_NAME   = CANARY_FLASH_SHORT
MOONSHINE_TINY_NAME = MOONSHINE_TINY_SHORT
CANARY_1B_FLASH_NAME = short_model_name(CANARY_DEFAULT_MODEL)
CANARY_1B_NC_NAME   = CANARY_1B_NC_SHORT
MOONSHINE_BASE_NAME = short_model_name(MOONSHINE_DEFAULT_MODEL)
GRANITE_8B_NAME     = short_model_name(GRANITE_8B_MODEL) \
                          .removeprefix(GRANITE_FAMILY_PREFIX)


def _fmt_wer(v: float, spec: str = ".2f") -> str:
    return f"{v:{spec}}"


def _fmt_wer_range(lo: float, hi: float) -> str:
    return f"{lo:g}–{hi:g}"


def _fmt_x(v: float) -> str:
    return f"{v:,}×".replace(",", " ")


def _fmt_x_range(lo: float, hi: float) -> str:
    return f"{lo:,}–{hi:,}×".replace(",", " ")


def comparison_rows() -> list[dict]:
    return [
        {"Backend":       CLI_BACKEND_CANARY_QWEN,
         "Model":         CANARY_QWEN_DEFAULT_MODEL,
         "WER (EN)":      f"{_fmt_wer(CANARY_QWEN_WER_PCT)} %",
         "RTFx":          _fmt_x(CANARY_QWEN_RTFX_X),
         "VRAM":          f"~{fmt_gb(CANARY_QWEN_VRAM_GB)}",
         "Languages":     "English",
         "License":       NEMO_LICENSE,
         "Install":       NEMO_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_CANARY,
         "Model":         " / ".join(short_model_name(m) for m in default_first(CANARY_DEFAULT_MODEL, ALTERNATE_MODEL_IDS[CLI_BACKEND_CANARY])),
         "WER (EN)":      f"{_fmt_wer(CANARY_WER_PCT)} % / {_fmt_wer(CANARY_FLASH_WER_PCT)} % / ~{_fmt_wer_range(*CANARY_1B_NC_WER_RANGE_PCT)} %",
         "RTFx":          f"{_fmt_x(CANARY_RTFX_X)} / {_fmt_x(CANARY_FLASH_RTFX_X)} / ~{_fmt_x(CANARY_1B_NC_RTFX_X)}",
         "VRAM":          f"~{fmt_gb_range(*CANARY_VRAM_RANGE_GB)} / ~{fmt_gb_range(*CANARY_FLASH_VRAM_RANGE_GB)} / ~{fmt_gb_range(*CANARY_1B_NC_VRAM_RANGE_GB)}",
         "Languages":     f"{CANARY_LANGS} + EN↔{{DE,FR,ES}}",
         "License":       f"{NEMO_LICENSE} ({CANARY_1B_NC_NAME}: {CANARY_1B_NC_LICENSE})",
         "Install":       NEMO_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_GRANITE,
         "Model":         " / ".join(short_model_name(m) for m in default_first(GRANITE_DEFAULT_MODEL, ALTERNATE_MODEL_IDS[CLI_BACKEND_GRANITE])),
         "WER (EN)":      f"{_fmt_wer(GRANITE_WER_PCT)} % / {_fmt_wer(GRANITE_2B_PLUS_WER_PCT)} % / {_fmt_wer(GRANITE_8B_WER_PCT)} %",
         "RTFx":          "—",
         "VRAM":          f"~{fmt_gb(GRANITE_VRAM_2B_GB)} / ~{fmt_gb(GRANITE_VRAM_2B_GB)} / ~{fmt_gb(GRANITE_VRAM_8B_GB)}",
         "Languages":     f"EN/FR/DE/ES/PT (+ JA/ZH for {GRANITE_8B_NAME})",
         "License":       GRANITE_LICENSE,
         "Install":       GRANITE_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_VOXTRAL,
         "Model":         VOXTRAL_MODEL,
         "WER (EN)":      f"~{_fmt_wer_range(*VOXTRAL_WER_RANGE_PCT)} %",
         "RTFx":          "—",
         "VRAM":          f"~{fmt_gb(VOXTRAL_VRAM_GB)}",
         "Languages":     f"{WHISPER_LANGUAGES}+ (multilingual)",
         "License":       VOXTRAL_LICENSE,
         "Install":       VOXTRAL_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_PARAKEET,
         "Model":         PARAKEET_MODEL,
         "WER (EN)":      f"~{_fmt_wer_range(*PARAKEET_WER_RANGE_PCT)} %",
         "RTFx":          f">{_fmt_x(PARAKEET_RTFX_X)}",
         "VRAM":          f"~{fmt_gb_range(*PARAKEET_VRAM_RANGE_GB)}",
         "Languages":     PARAKEET_LANGUAGES,
         "License":       NEMO_LICENSE,
         "Install":       PARAKEET_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_MOONSHINE,
         "Model":         " / ".join(default_first(MOONSHINE_DEFAULT_MODEL, ALTERNATE_MODEL_IDS[CLI_BACKEND_MOONSHINE])),
         "WER (EN)":      f"{_fmt_wer(MOONSHINE_WER_PCT)} %",
         "RTFx":          f"{_fmt_x(MOONSHINE_RTFX_X)} / faster",
         "VRAM":          f"<{fmt_gb(MOONSHINE_VRAM_GB)}",
         "Languages":     "English",
         "License":       MOONSHINE_LICENSE,
         "Install":       MOONSHINE_PIP_INSTALL},
        {"Backend":       f"{CLI_BACKEND_FW} ({FW_MODEL_LARGE_V3})",
         "Model":         FW_MODEL_LARGE_V3,
         "WER (EN)":      f"{_fmt_wer(FW_LARGE_V3_WER_PCT, '.1f')} %",
         "RTFx":          f"{_fmt_x(FW_LARGE_V3_RTFX_X)} vs {OW_PKG_NAME}",
         "VRAM":          f"~{fmt_gb(FW_LARGE_V3_VRAM_GB)}",
         "Languages":     f"{WHISPER_LANGUAGES}+",
         "License":       FW_LICENSE,
         "Install":       FW_PIP_INSTALL},
        {"Backend":       f"{CLI_BACKEND_FW} ({FW_MODEL_TURBO})",
         "Model":         FW_DEFAULT_MODEL,
         "WER (EN)":      f"{_fmt_wer(FW_TURBO_WER_PCT)} %",
         "RTFx":          f"{_fmt_x(FW_TURBO_RTFX_X)} vs {OW_PKG_NAME}",
         "VRAM":          f"~{fmt_gb(FW_TURBO_VRAM_GB)}",
         "Languages":     f"{WHISPER_LANGUAGES}+",
         "License":       FW_LICENSE,
         "Install":       FW_PIP_INSTALL},
        {"Backend":       f"{CLI_BACKEND_FW} ({FW_MODEL_DISTIL})",
         "Model":         FW_MODEL_DISTIL,
         "WER (EN)":      f"~{_fmt_wer(FW_DISTIL_WER_PCT, '.1f')} %",
         "RTFx":          f"{_fmt_x(FW_DISTIL_RTFX_X)} vs {OW_PKG_NAME}",
         "VRAM":          f"~{fmt_gb(FW_DISTIL_VRAM_GB)}",
         "Languages":     "English only",
         "License":       FW_LICENSE,
         "Install":       FW_PIP_INSTALL},
        {"Backend":       CLI_BACKEND_WHISPER,
         "Model":         f"{WHISPER_SIZE_LARGE} / {default_model_for(CLI_BACKEND_WHISPER)} / …",
         "WER (EN)":      f"{_fmt_wer_range(*WHISPER_WER_RANGE_PCT)} %",
         "RTFx":          f"{_fmt_x(1)} (baseline)",
         "VRAM":          f"~{fmt_gb(OW_VRAM_GB)}",
         "Languages":     f"{WHISPER_LANGUAGES}+",
         "License":       WHISPER_LICENSE,
         "Install":       OW_PIP_INSTALL},
    ]


TAB_KEY_TITLE = "title"
TAB_KEY_NOTE  = "note"
TAB_KEY_CODE  = "code"


def install_tabs() -> list[dict]:
    return [
        {TAB_KEY_TITLE: FW_PKG_NAME,
         TAB_KEY_NOTE:  f"**Recommended for most use cases** — {_fmt_x_range(FW_LARGE_V3_RTFX_X, FW_TURBO_RTFX_X)} faster than {OW_PKG_NAME}, same accuracy, already a dependency of this suite.",
         TAB_KEY_CODE:  f"# {FW_PKG_NAME} is already in requirements.txt\n"
                        f"{FW_PIP_INSTALL}\n\n"
                        "# Model weights are downloaded automatically on first run.\n"
                        f"# Default: {FW_DEFAULT_MODEL}  (~{fmt_gb(FW_MODEL_DOWNLOAD_GB)} download)\n"
                        f"# English-only turbo:      {FW_MODEL_DISTIL}  (~{fmt_gb(FW_MODEL_DOWNLOAD_GB)})\n"
                        f"# Best multilingual:       {FW_MODEL_LARGE_V3}  (~{fmt_gb(FW_MODEL_DOWNLOAD_GB)})"},
        {TAB_KEY_TITLE: f"Parakeet ({CLI_BACKEND_PARAKEET})",
         TAB_KEY_NOTE:  f"**{CLI_BACKEND_PARAKEET}** (>{_fmt_x(PARAKEET_RTFX_X)} RTFx) runs on transformers — no NeMo. "
                        "It transcribes all of the audio (no VAD), so short replies are not dropped.",
         TAB_KEY_CODE:  f"{PARAKEET_PIP_INSTALL}\n\n"
                        f"# Model weights ({PARAKEET_MODEL}) download on first run."},
        {TAB_KEY_TITLE: f"NeMo ({CLI_BACKEND_CANARY} / {CLI_BACKEND_CANARY_QWEN})",
         TAB_KEY_NOTE:  f"**{CLI_BACKEND_CANARY}** and **{CLI_BACKEND_CANARY_QWEN}** ({_fmt_wer(CANARY_QWEN_WER_PCT)}% WER) — both use the same NeMo package.",
         TAB_KEY_CODE:  f"{NEMO_PIP_INSTALL}\n\n"
                        "# If pip fails building the CUDA / triton dependencies:\n"
                        f"{NEMO_PIP_INSTALL} -U --no-deps\n"
                        "pip install hydra-core omegaconf pytorch-lightning"},
        {TAB_KEY_TITLE: "Granite Speech",
         TAB_KEY_NOTE:  f"**IBM Granite Speech 3.3** — {GRANITE_LICENSE}. Default is the **{GRANITE_DEFAULT_MODEL.rsplit('-', 1)[-1].upper()}** variant: "
                        f"~{fmt_gb(GRANITE_VRAM_2B_GB)} VRAM, {_fmt_wer(GRANITE_WER_PCT)} % WER. Switch to `{GRANITE_8B_NAME}` for ~{_fmt_wer(GRANITE_8B_WER_GAIN_PCT)} % ",
         TAB_KEY_CODE:  f"{GRANITE_PIP_INSTALL}\n\n"
                        f"# Model is downloaded from HuggingFace on first run (~{fmt_gb(GRANITE_VRAM_2B_GB)} for 2b, ~{fmt_gb(GRANITE_VRAM_8B_GB)} for 8b).\n"
                        "# No HF token required (models are public).\n"
                        "# Check latest usage at:\n"
                        f"# https://huggingface.co/{GRANITE_DEFAULT_MODEL}"},
        {TAB_KEY_TITLE: OW_PKG_NAME,
         TAB_KEY_NOTE:  f"**Original OpenAI Whisper** — slowest, but {WHISPER_LANGUAGES} languages and {WHISPER_LICENSE} license.",
         TAB_KEY_CODE:  f"{OW_PIP_INSTALL}\n"
                        "# Also needs ffmpeg:\n"
                        "sudo apt install ffmpeg  # Debian/Ubuntu\n"
                        "# or: sudo dnf install ffmpeg (Fedora), brew install ffmpeg (macOS)"},
    ]


def installed_backends(backends=CLI_BACKENDS) -> list[str]:
    return [b for b in backends
            if importlib.util.find_spec(CLI_BACKEND_MODULES[b]) is not None]


def backend_help() -> str:
    return (
        f"{CLI_BACKEND_PARAKEET:<15}— fastest (>{_fmt_x(PARAKEET_RTFX_X)} RTFx), ~{_fmt_wer_range(*PARAKEET_WER_RANGE_PCT)}% WER, ~{fmt_gb_range(*PARAKEET_VRAM_RANGE_GB)} VRAM\n"
        f"{CLI_BACKEND_CANARY:<15}— encoder-decoder (AED) family. {CANARY_1B_FLASH_NAME} (default), {CANARY_FLASH_NAME} ({_fmt_x(CANARY_FLASH_RTFX_X)} RTFx) or {CANARY_1B_NC_NAME} ({CANARY_1B_NC_LICENSE})\n"
        f"{CLI_BACKEND_CANARY_QWEN:<15}— Speech-LLM, BEST WER ({_fmt_wer(CANARY_QWEN_WER_PCT)}%), ~{fmt_gb(CANARY_QWEN_VRAM_GB)} VRAM. Needs NeMo ≥{NEMO_MIN_VERSION}\n"
        f"{CLI_BACKEND_FW:<15}— Whisper quality, {_fmt_x_range(FW_LARGE_V3_RTFX_X, FW_TURBO_RTFX_X)} faster, {WHISPER_LANGUAGES} languages\n"
        f"{CLI_BACKEND_VOXTRAL:<15}— best for multilingual, {fmt_gb(VOXTRAL_VRAM_GB)} VRAM\n"
        f"{CLI_BACKEND_WHISPER:<15}— original OpenAI Whisper, slowest, {WHISPER_LANGUAGES} languages\n"
        f"{CLI_BACKEND_GRANITE:<15}— IBM {GRANITE_LICENSE}; default {GRANITE_DEFAULT_MODEL.split('/')[-1]} (~{fmt_gb(GRANITE_VRAM_2B_GB)} VRAM, {_fmt_wer(GRANITE_WER_PCT)}% WER)\n"
        f"{CLI_BACKEND_MOONSHINE:<15}— tiny ({MOONSHINE_PARAMS_M}M), <{fmt_gb(MOONSHINE_VRAM_GB)} VRAM, {_fmt_wer(MOONSHINE_WER_PCT)}% WER, English-only, {MOONSHINE_LICENSE}"
    )


PICK_KEY_LABEL      = "label"
PICK_KEY_DEFAULT    = "default"
PICK_KEY_ALTERNATES = "alternates"
PICK_KEY_HELP       = "help"


def default_model_inputs() -> dict[str, str]:
    return {
        CLI_BACKEND_WHISPER:     default_model_for(CLI_BACKEND_WHISPER),
        CLI_BACKEND_FW:          default_model_for(CLI_BACKEND_FW),
        CLI_BACKEND_GRANITE:     GRANITE_DEFAULT_MODEL,
        CLI_BACKEND_CANARY:      CANARY_DEFAULT_MODEL,
        CLI_BACKEND_CANARY_QWEN: CANARY_QWEN_DEFAULT_MODEL,
        CLI_BACKEND_MOONSHINE:   MOONSHINE_DEFAULT_MODEL,
    }


def model_picker_spec(backend: str) -> dict | None:
    if backend == CLI_BACKEND_WHISPER:
        return {
            PICK_KEY_LABEL: "Whisper model size",
            PICK_KEY_DEFAULT: default_model_for(CLI_BACKEND_WHISPER),
            PICK_KEY_ALTERNATES: OW_MODEL_SIZES,
            PICK_KEY_HELP: f"{default_model_for(CLI_BACKEND_WHISPER)} = Large-v3 Turbo (recommended), {WHISPER_SIZE_LARGE} = Large-v3",
        }
    if backend == CLI_BACKEND_FW:
        return {
            PICK_KEY_LABEL: "faster-whisper model",
            PICK_KEY_DEFAULT: default_model_for(CLI_BACKEND_FW),
            PICK_KEY_ALTERNATES: FW_MODEL_SIZES,
            PICK_KEY_HELP: (
                f"{FW_MODEL_TURBO}  — {_fmt_wer(FW_TURBO_WER_PCT)}% WER, ~{fmt_gb(FW_TURBO_VRAM_GB)}, {_fmt_x(FW_TURBO_RTFX_X)} faster (recommended)\n"
                f"{FW_MODEL_LARGE_V3}        — {_fmt_wer(FW_LARGE_V3_WER_PCT, '.1f')}% WER, ~{fmt_gb(FW_LARGE_V3_VRAM_GB)}, best multilingual quality\n"
                f"{FW_MODEL_DISTIL} — ~{_fmt_wer(FW_DISTIL_WER_PCT, '.1f')}% WER, ~{fmt_gb(FW_DISTIL_VRAM_GB)}, English-only, {_fmt_x(FW_DISTIL_RTFX_X)} faster"
            ),
        }
    if backend == CLI_BACKEND_GRANITE:
        return {
            PICK_KEY_LABEL: "Granite model ID",
            PICK_KEY_DEFAULT: GRANITE_DEFAULT_MODEL,
            PICK_KEY_ALTERNATES: ALTERNATE_MODEL_IDS[CLI_BACKEND_GRANITE],
            PICK_KEY_HELP: (
                f"HuggingFace model ID; fits in ~{fmt_gb(GRANITE_VRAM_2B_GB)} VRAM. "
                f"Use '{GRANITE_8B_MODEL}' for ~{_fmt_wer(GRANITE_8B_WER_GAIN_PCT)} % better WER (~{fmt_gb(GRANITE_VRAM_8B_GB)} VRAM), "
                f"or '{GRANITE_2B_PLUS_MODEL}' for the newest line (needs transformers≥5.8)."
            ),
        }
    if backend == CLI_BACKEND_CANARY:
        return {
            PICK_KEY_LABEL: "Canary model",
            PICK_KEY_DEFAULT: CANARY_DEFAULT_MODEL,
            PICK_KEY_ALTERNATES: ALTERNATE_MODEL_IDS[CLI_BACKEND_CANARY],
            PICK_KEY_HELP: (
                f"{CANARY_1B_FLASH_NAME:<18}— default: {_fmt_wer(CANARY_WER_PCT)}% WER, {_fmt_x(CANARY_RTFX_X)} RTFx, ~{fmt_gb_range(*CANARY_VRAM_RANGE_GB)} VRAM, {CANARY_LANGS}, {NEMO_LICENSE}\n"
                f"{CANARY_FLASH_NAME} — tiny + {_fmt_x(CANARY_FLASH_RTFX_X)} RTFx, {_fmt_wer(CANARY_FLASH_WER_PCT)}% WER, {CANARY_LANGS}\n"
                f"{CANARY_1B_NC_NAME:<18}— older canary, ~{fmt_gb_range(*CANARY_1B_NC_VRAM_RANGE_GB)} VRAM; {CANARY_1B_NC_LICENSE}"
            ),
        }
    if backend == CLI_BACKEND_CANARY_QWEN:
        return {
            PICK_KEY_LABEL: "Canary-Qwen model ID",
            PICK_KEY_DEFAULT: CANARY_QWEN_DEFAULT_MODEL,
            PICK_KEY_ALTERNATES: (),
            PICK_KEY_HELP: "English-only.",
        }
    if backend == CLI_BACKEND_MOONSHINE:
        return {
            PICK_KEY_LABEL: "Moonshine model",
            PICK_KEY_DEFAULT: MOONSHINE_DEFAULT_MODEL,
            PICK_KEY_ALTERNATES: ALTERNATE_MODEL_IDS[CLI_BACKEND_MOONSHINE],
            PICK_KEY_HELP: (
                f"{MOONSHINE_BASE_NAME} — {MOONSHINE_PARAMS_M}M params, {_fmt_wer(MOONSHINE_WER_PCT)}% WER, {_fmt_x(MOONSHINE_RTFX_X)} RTFx (default)\n"
                f"{MOONSHINE_TINY_NAME} — {MOONSHINE_TINY_PARAMS_M}M params, fastest, slightly worse WER"
            ),
        }
    return None


def model_input_warning(backend: str) -> str | None:
    if backend == CLI_BACKEND_CANARY_QWEN:
        return (
            f"**{CLI_BACKEND_CANARY_QWEN}** is the most accurate backend on the leaderboard (lowest WER) but needs "
            f"NeMo ≥ {NEMO_MIN_VERSION} with the `speechlm2` module. If your install is older, "
            "the run will fail with a clear upgrade message."
        )
    return None

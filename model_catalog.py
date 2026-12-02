WHISPER_SIZE_LARGE = "large"
WHISPER_SIZE_MEDIUM = "medium"
WHISPER_SIZE_SMALL = "small"
WHISPER_SIZE_BASE = "base"
WHISPER_SIZE_TINY = "tiny"
WHISPER_SIZE_NAMES = (WHISPER_SIZE_LARGE, WHISPER_SIZE_MEDIUM,
                      WHISPER_SIZE_SMALL, WHISPER_SIZE_BASE,
                      WHISPER_SIZE_TINY)
TS_MODEL_DEFAULT = WHISPER_SIZE_TINY
FW_BEAM_SIZE = 1

CLI_FLAG_BACKEND        = "-b"
CLI_FLAG_NUM_SPEAKERS   = "-n"
CLI_FLAG_OUTPUT         = "-o"
CLI_FLAG_MIN_SPEAKERS   = "--min-speakers"
CLI_FLAG_MAX_SPEAKERS   = "--max-speakers"
CLI_FLAG_LANGUAGE       = "--language"
CLI_FLAG_HF_TOKEN       = "--hf-token"
CLI_FLAG_DIAR_BACKEND   = "--diar-backend"
CLI_FLAG_DIAR_MODEL     = "--diar-model"
CLI_FLAG_VAD_MIN_ON     = "--vad-min-dur-on"
CLI_FLAG_VAD_MIN_OFF    = "--vad-min-dur-off"
CLI_FLAG_CLUST_THRESH   = "--clust-threshold"
CLI_FLAG_MIN_CLUSTER    = "--min-cluster-size"
CLI_FLAG_MAX_DURATION   = "--max-duration"
CLI_FLAG_NO_DIARIZE     = "--no-diarize"
CLI_FLAG_NO_HIGHPASS    = "--no-highpass"
CLI_FLAG_HP_CUTOFF      = "--hp-cutoff"
CLI_FLAG_NO_NORMALIZE   = "--no-normalize"
CLI_FLAG_TARGET_DB      = "--target-db"
CLI_FLAG_COMPRESS       = "--compress"
CLI_FLAG_COMPRESS_RATIO = "--compress-ratio"
CLI_FLAG_COMPRESS_THR   = "--compress-threshold"
CLI_FLAG_NOISE_GATE     = "--noise-gate"
CLI_FLAG_GATE_THRESH    = "--gate-threshold"
CLI_FLAG_NOISE_REDUCE   = "--noise-reduce"
CLI_FLAG_COMPRESS_ATTACK  = "--compress-attack-ms"
CLI_FLAG_COMPRESS_RELEASE = "--compress-release-ms"
CLI_FLAG_GATE_HOLD        = "--gate-hold-ms"
CLI_FLAG_GATE_REDUCTION   = "--gate-reduction-db"
CLI_FLAG_NR_STRENGTH      = "--nr-prop-decrease"
CLI_FLAG_NR_PROFILE       = "--nr-profile-sec"
CLI_FLAG_ESTIMATE       = "--estimate"
CLI_FLAG_WHISPER_MODEL     = "--whisper-model"
CLI_FLAG_FW_MODEL          = "--fw-model"
CLI_FLAG_GRANITE_MODEL     = "--granite-model"
CLI_FLAG_CANARY_MODEL      = "--canary-model"
CLI_FLAG_CANARY_QWEN_MODEL = "--canary-qwen-model"
CLI_FLAG_MOONSHINE_MODEL   = "--moonshine-model"

FW_MODEL_TURBO    = "large-v3-turbo"
FW_MODEL_LARGE_V3 = "large-v3"
FW_MODEL_DISTIL   = "distil-large-v3"
FW_MODEL_SIZES = (
    FW_MODEL_TURBO, FW_MODEL_LARGE_V3, FW_MODEL_DISTIL,
    *WHISPER_SIZE_NAMES[1:],
)
FW_CPU_COMPUTE_TYPE = "int8"

CLI_BACKEND_PARAKEET    = "parakeet"
CLI_BACKEND_CANARY      = "canary"
CLI_BACKEND_CANARY_QWEN = "canary_qwen"
CLI_BACKEND_FW          = "faster_whisper"
CLI_BACKEND_VOXTRAL     = "voxtral"
CLI_BACKEND_WHISPER     = "whisper"
CLI_BACKEND_GRANITE     = "granite"
CLI_BACKEND_MOONSHINE   = "moonshine"

BACKEND_MODEL_FLAGS: dict[str, tuple[str, str | None]] = {
    CLI_BACKEND_WHISPER:      (CLI_FLAG_WHISPER_MODEL, "turbo"),
    CLI_BACKEND_FW:           (CLI_FLAG_FW_MODEL, FW_MODEL_TURBO),
    CLI_BACKEND_GRANITE:      (CLI_FLAG_GRANITE_MODEL, "ibm-granite/granite-speech-3.3-2b"),
    CLI_BACKEND_CANARY:       (CLI_FLAG_CANARY_MODEL, "nvidia/canary-1b-flash"),
    CLI_BACKEND_CANARY_QWEN:  (CLI_FLAG_CANARY_QWEN_MODEL, "nvidia/canary-qwen-2.5b"),
    CLI_BACKEND_MOONSHINE:    (CLI_FLAG_MOONSHINE_MODEL, "UsefulSensors/moonshine-base"),
}

def default_first(default: str, options) -> list[str]:
    return [default, *(o for o in options if o != default)]


def default_model_for(backend: str) -> str | None:
    flag, model = BACKEND_MODEL_FLAGS.get(backend, (None, None))
    return model

ALTERNATE_MODEL_IDS: dict[str, tuple[str, ...]] = {
    CLI_BACKEND_CANARY:    ("nvidia/canary-180m-flash", "nvidia/canary-1b"),
    CLI_BACKEND_GRANITE:   ("ibm-granite/granite-speech-4.1-2b-plus",
                            "ibm-granite/granite-speech-3.3-8b"),
    CLI_BACKEND_MOONSHINE: ("UsefulSensors/moonshine-tiny",),
}

def short_model_name(model_id: str, *, strip_prefix: str = "") -> str:
    return model_id.rsplit("/", 1)[-1].removeprefix(strip_prefix)


CANARY_FLASH_MODEL   = ALTERNATE_MODEL_IDS[CLI_BACKEND_CANARY][0]
CANARY_1B_NC_MODEL   = ALTERNATE_MODEL_IDS[CLI_BACKEND_CANARY][1]
MOONSHINE_TINY_MODEL = ALTERNATE_MODEL_IDS[CLI_BACKEND_MOONSHINE][0]
CANARY_FLASH_SHORT   = short_model_name(CANARY_FLASH_MODEL)
CANARY_1B_NC_SHORT   = short_model_name(CANARY_1B_NC_MODEL)
MOONSHINE_TINY_SHORT = short_model_name(MOONSHINE_TINY_MODEL)
GRANITE_2B_PLUS_MODEL = ALTERNATE_MODEL_IDS[CLI_BACKEND_GRANITE][0]
GRANITE_8B_MODEL      = ALTERNATE_MODEL_IDS[CLI_BACKEND_GRANITE][1]
MOONSHINE_FAMILY_PREFIX = "moonshine-"
MOONSHINE_TINY_LABEL = MOONSHINE_TINY_SHORT.removeprefix(MOONSHINE_FAMILY_PREFIX)
GRANITE_FAMILY_PREFIX = "granite-speech-"

PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
PARAKEET_PIP_INSTALL = "pip install 'transformers>=5.10.0' 'librosa>=0.11,<1'"
PARAKEET_LANGUAGES = "25 European languages (auto-detected)"

VOXTRAL_MODEL = "mistralai/Voxtral-Mini-3B-2507"


OW_MODEL_SIZES = WHISPER_SIZE_NAMES

CLI_BACKENDS = (
    CLI_BACKEND_FW, CLI_BACKEND_PARAKEET, CLI_BACKEND_CANARY,
    CLI_BACKEND_CANARY_QWEN, CLI_BACKEND_VOXTRAL, CLI_BACKEND_WHISPER,
    CLI_BACKEND_GRANITE, CLI_BACKEND_MOONSHINE,
)

CLI_BACKEND_MODULES = {
    CLI_BACKEND_FW:           "faster_whisper",
    CLI_BACKEND_PARAKEET:     "librosa",
    CLI_BACKEND_CANARY:       "nemo",
    CLI_BACKEND_CANARY_QWEN:  "nemo",
    CLI_BACKEND_VOXTRAL:      "transformers",
    CLI_BACKEND_WHISPER:      "whisper",
    CLI_BACKEND_GRANITE:      "transformers",
    CLI_BACKEND_MOONSHINE:    "transformers",
}

LEADERBOARD_SNAPSHOT = "April 2026"
CANARY_QWEN_WER_PCT = 5.63
GRANITE_WER_PCT = 6.00
CANARY_WER_PCT = 6.35
CANARY_FLASH_WER_PCT = 7.12
MOONSHINE_WER_PCT = 9.99
FW_LARGE_V3_WER_PCT = 7.4
FW_TURBO_WER_PCT = 7.75
FW_DISTIL_WER_PCT = 7.5
GRANITE_2B_PLUS_WER_PCT = 5.71
GRANITE_8B_WER_PCT      = 5.85

CANARY_QWEN_VRAM_GB  = 6
GRANITE_VRAM_2B_GB   = 6
GRANITE_VRAM_8B_GB   = 16
FW_TURBO_VRAM_GB     = 6
FW_LARGE_V3_VRAM_GB  = 10
FW_DISTIL_VRAM_GB    = 5
FW_MODEL_DOWNLOAD_GB = 3

FW_LARGE_V3_RTFX_X = 4
FW_TURBO_RTFX_X    = 6
FW_DISTIL_RTFX_X   = 6

CANARY_QWEN_RTFX_X = 418
CANARY_RTFX_X      = 1045
CANARY_1B_NC_RTFX_X = 250
CANARY_FLASH_RTFX_X = 1233
PARAKEET_RTFX_X    = 2000
MOONSHINE_RTFX_X   = 565
MOONSHINE_PARAMS_M = 61
MOONSHINE_TINY_PARAMS_M = 27
MOONSHINE_VRAM_GB  = 1
VOXTRAL_VRAM_GB    = 9.5
PARAKEET_WER_RANGE_PCT = (6, 7)
CANARY_1B_NC_WER_RANGE_PCT = (6, 7)
VOXTRAL_WER_RANGE_PCT  = (5, 6)
WHISPER_WER_RANGE_PCT  = (7, 10)
GRANITE_LICENSE   = "Apache 2.0"
MOONSHINE_LICENSE = "MIT"
WHISPER_LICENSE   = "MIT"
NEMO_LICENSE      = "CC-BY-4.0"
CANARY_1B_NC_LICENSE = "CC-BY-NC-4.0, non-commercial only"
FW_LICENSE        = "MIT / Apache"
VOXTRAL_LICENSE   = GRANITE_LICENSE

WHISPER_LANGUAGES = 99

CANARY_LANGS = "EN/DE/FR/ES"

LANG_HINT_PLACEHOLDER = "e.g. en, de, fr"

GRANITE_8B_WER_GAIN_PCT = 0.15

CANARY_VRAM_RANGE_GB   = (4, 6)
CANARY_1B_NC_VRAM_RANGE_GB = (4, 6)
CANARY_FLASH_VRAM_RANGE_GB = (1, 2)
PARAKEET_VRAM_RANGE_GB = (2, 3)
OW_VRAM_GB         = 6

NEMO_MIN_VERSION = "2.5.0"

NEMO_PIP_INSTALL = f"pip install -U 'nemo_toolkit[asr,tts,speechlm]>={NEMO_MIN_VERSION}'"

OW_PKG_NAME = "openai-whisper"
OW_PIP_INSTALL = f"pip install {OW_PKG_NAME} torch"
FW_PKG_NAME = "faster-whisper"
FW_PIP_INSTALL = f"pip install {FW_PKG_NAME}"

GRANITE_PIP_INSTALL = "pip install transformers accelerate soundfile peft"

VOXTRAL_PIP_INSTALL = "pip install transformers accelerate"
MOONSHINE_PIP_INSTALL = "pip install 'transformers>=4.40.0'"

DIAR_BACKEND_WHISPERX = "whisperx"
DIAR_BACKEND_PYANNOTE = "pyannote"

DIAR_MODEL_DEFAULTS: dict[str, str] = {
    DIAR_BACKEND_WHISPERX: "pyannote/speaker-diarization-community-1",
    DIAR_BACKEND_PYANNOTE: "pyannote/speaker-diarization-community-1",
}

def default_diar_model(backend: str) -> str:
    return DIAR_MODEL_DEFAULTS.get(backend, DIAR_MODEL_DEFAULTS[DIAR_BACKEND_WHISPERX])

TIMESTAMP_FMT = "%Y-%m-%d_%H-%M-%S"
TIMESTAMP_FMT_COMPACT = "%Y%m%d_%H%M%S"

from __future__ import annotations

import inspect

import engine_bridge

engine_bridge.ensure_path()

import asr_backends  # noqa: E402  (engine dir on sys.path)
import transcribe_meeting as tm  # noqa: E402

import asr_catalog  # noqa: E402
from model_catalog import (ALTERNATE_MODEL_IDS, CANARY_1B_NC_MODEL,  # noqa: E402
                           CLI_BACKEND_CANARY, default_model_for)

FLASH_1B = "nvidia/canary-1b-flash"
NC_1B = "nvidia/canary-1b"


def test_the_catalog_cli_and_engine_agree_on_the_flash_default():
    assert default_model_for(CLI_BACKEND_CANARY) == FLASH_1B
    assert tm.build_parser().parse_args(["a.wav"]).canary_model == FLASH_1B
    sig = inspect.signature(asr_backends.transcribe_canary)
    assert sig.parameters["model_name"].default == FLASH_1B


def test_canary_1b_stays_selectable_and_is_marked_non_commercial():
    assert CANARY_1B_NC_MODEL == NC_1B
    assert NC_1B in ALTERNATE_MODEL_IDS[CLI_BACKEND_CANARY]
    spec = asr_catalog.model_picker_spec(CLI_BACKEND_CANARY)
    assert spec[asr_catalog.PICK_KEY_DEFAULT] == FLASH_1B
    assert NC_1B in spec[asr_catalog.PICK_KEY_ALTERNATES]
    assert "CC-BY-NC-4.0" in spec[asr_catalog.PICK_KEY_HELP]
    assert "CC-BY-NC-4.0" in asr_catalog.backend_help()
    row = next(r for r in asr_catalog.comparison_rows()
               if r["Backend"] == CLI_BACKEND_CANARY)
    assert row["Model"].startswith("canary-1b-flash")
    assert "CC-BY-NC-4.0" in row["License"]
    assert "CC-BY-NC-4.0" in tm.build_parser().format_help()

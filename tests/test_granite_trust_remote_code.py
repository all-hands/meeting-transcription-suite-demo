from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine_bridge  # noqa: E402

engine_bridge.ensure_path()

import asr_backends  # noqa: E402
import asr_catalog  # noqa: E402
import transcribe_meeting  # noqa: E402
from model_catalog import (  # noqa: E402
    ALTERNATE_MODEL_IDS, CLI_BACKEND_GRANITE,
)

ATTACKER_REPO = "attacker-org/attacker-speech-model"


class _Stop(Exception): ...


@pytest.fixture
def granite_sinks(monkeypatch):
    calls = []

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("processor", model_id, kwargs))
            return object()

    class AutoModelForSpeechSeq2Seq:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("model", model_id, kwargs))
            raise _Stop()

    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = AutoProcessor
    transformers.AutoModelForSpeechSeq2Seq = AutoModelForSpeechSeq2Seq
    torchaudio = types.ModuleType("torchaudio")
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torchaudio", torchaudio)
    return calls


def _run_granite(**kwargs):
    with pytest.raises(_Stop):
        asr_backends.transcribe_granite("unused.wav", model_name=ATTACKER_REPO, **kwargs)


def test_granite_remote_code_is_off_at_both_sinks_by_default(granite_sinks):
    _run_granite()
    assert [c[0] for c in granite_sinks] == ["processor", "model"]
    for _, model_id, kwargs in granite_sinks:
        assert model_id == ATTACKER_REPO
        assert kwargs["trust_remote_code"] is False


def test_granite_remote_code_follows_an_explicit_opt_in_at_both_sinks(granite_sinks):
    _run_granite(trust_remote_code=True)
    assert [c[0] for c in granite_sinks] == ["processor", "model"]
    assert all(kwargs["trust_remote_code"] is True for _, _, kwargs in granite_sinks)


def test_cli_flag_defaults_off_and_reaches_the_granite_backend_when_given():
    parser = transcribe_meeting.build_parser()
    off = parser.parse_args(["a.wav", "--backend", "granite"])
    assert off.trust_remote_code is False
    assert asr_backends.BACKENDS["granite"].kwargs(off)["trust_remote_code"] is False

    on = parser.parse_args(["a.wav", "--backend", "granite", "--trust-remote-code"])
    assert asr_backends.BACKENDS["granite"].kwargs(on)["trust_remote_code"] is True


def test_granite_picker_offers_the_vetted_menu_not_free_text():
    spec = asr_catalog.model_picker_spec(CLI_BACKEND_GRANITE)
    assert spec[asr_catalog.PICK_KEY_ALTERNATES] == ALTERNATE_MODEL_IDS[CLI_BACKEND_GRANITE]
    assert spec[asr_catalog.PICK_KEY_ALTERNATES], "granite picker must not be free text"

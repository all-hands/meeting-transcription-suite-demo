from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import live_backends as lb
from live_page_fakes import fake_audio_input

PAGE = Path(__file__).resolve().parent.parent / "pages" / "10_Live_Transcription.py"


@pytest.fixture
def page(monkeypatch):
    if not lb.LIVE_BACKENDS[lb.LIVE_BACKEND_FW].available:
        pytest.skip("faster-whisper not installed")
    monkeypatch.setattr(lb.LIVE_BACKENDS[lb.LIVE_BACKEND_MOONSHINE], "available", True)
    fake_audio_input(monkeypatch)
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _language(at):
    return next(s for s in at.selectbox if s.label == "Language")


def _switch_backend(at, backend):
    model = at.selectbox(key="model_choice")
    label = next(o for o in model.options if o.startswith(f"{backend} "))
    model.select(label).run()
    assert not at.exception, [e.value for e in at.exception]


def test_first_render_defaults_to_the_engine_language(page):
    assert _language(page).value == lb.DEFAULT_LANGUAGE


def test_a_pick_survives_switching_backends_both_ways(page):
    _language(page).select("de").run()
    _switch_backend(page, lb.LIVE_BACKEND_MOONSHINE)
    assert lb.LANG_AUTO not in _language(page).options
    assert _language(page).value == "de"
    _switch_backend(page, lb.LIVE_BACKEND_FW)
    assert lb.LANG_AUTO in _language(page).options
    assert _language(page).value == "de"


def test_auto_falls_back_to_the_default_on_a_backend_without_it(page):
    _language(page).select(lb.LANG_AUTO).run()
    assert _language(page).value == lb.LANG_AUTO
    _switch_backend(page, lb.LIVE_BACKEND_MOONSHINE)
    assert _language(page).value == lb.DEFAULT_LANGUAGE

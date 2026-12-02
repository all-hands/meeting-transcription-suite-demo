from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = [REPO / "app.py", *sorted((REPO / "pages").glob("*.py"))]
NEEDS_ENGINE = {"4_Diarization_Cleanup.py", "7_Polish.py", "8_Condense.py",
                 "9_Transcript_Summary.py", "3_Transcribe.py",
                 "11_Review_Transcript.py"}


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_boots_without_exception(script):
    at = AppTest.from_file(str(script), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("name", sorted(NEEDS_ENGINE))
def test_engine_gated_pages_show_the_friendly_error_without_it(name, monkeypatch):
    import engine_bridge
    monkeypatch.setattr(engine_bridge, "ENGINE_DIR", REPO / "no-such-engine")
    at = AppTest.from_file(str(REPO / "pages" / name), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("engine" in e.value and "incomplete" in e.value for e in at.error)


def test_default_audio_env_seeds_the_shared_path_once(monkeypatch, tmp_path):
    from widgets import AUDIO_PATH_KEY, DEFAULT_AUDIO_ENV
    wav = tmp_path / "demo.wav"
    wav.write_bytes(b"")
    monkeypatch.setenv(DEFAULT_AUDIO_ENV, str(wav))
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=60).run()
    assert at.session_state[AUDIO_PATH_KEY] == str(wav)
    at.session_state[AUDIO_PATH_KEY] = "/picked/other.wav"
    at.session_state[f"{AUDIO_PATH_KEY}_input"] = "/picked/other.wav"
    at.run()
    assert at.session_state[AUDIO_PATH_KEY] == "/picked/other.wav"

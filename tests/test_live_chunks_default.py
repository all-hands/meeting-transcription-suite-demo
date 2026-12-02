import tempfile
from pathlib import Path

import platformdirs
from streamlit.testing.v1 import AppTest

from live_page_fakes import fake_audio_input

PAGE = Path(__file__).resolve().parent.parent / "pages" / "10_Live_Transcription.py"


def test_chunks_directory_default_is_the_private_cache_not_tmp(monkeypatch):
    fake_audio_input(monkeypatch)
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]

    default = at.text_input(key="save_chunks_dir").value

    assert default == str(Path(platformdirs.user_cache_dir("transcribe_meeting")) / "live_chunks")
    assert not default.startswith("/tmp")
    assert not Path(default).is_relative_to(Path(tempfile.gettempdir()))

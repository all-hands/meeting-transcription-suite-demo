import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import live_asr
import live_backends
from live_backends import _imports_ok

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_site(tmp_path, monkeypatch):
    (tmp_path / "brk_oserror").mkdir()
    (tmp_path / "brk_oserror" / "__init__.py").write_text(
        'raise OSError("libcudnn.so.9: cannot open shared object file")\n')
    (tmp_path / "brk_runtime.py").write_text('raise RuntimeError("lazy import failed")\n')
    sub = tmp_path / "brk_parent" / "collections" / "asr"
    sub.mkdir(parents=True)
    (tmp_path / "brk_parent" / "__init__.py").write_text('raise RuntimeError("parent ran")\n')
    (tmp_path / "brk_parent" / "collections" / "__init__.py").write_text("")
    (sub / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in [m for m in sys.modules if m.startswith("brk_")]:
        sys.modules.pop(name, None)


def test_broken_packages_are_found_without_executing(fake_site):
    assert _imports_ok("brk_oserror") is True
    assert _imports_ok("brk_runtime") is True
    assert _imports_ok("brk_parent.collections.asr") is True
    assert not any(m.startswith("brk_") for m in sys.modules)


def test_absent_packages_read_unavailable(fake_site):
    assert _imports_ok("no_such_pkg_xyz") is False
    assert _imports_ok("brk_parent.collections.missing") is False
    assert _imports_ok("brk_runtime.sub") is False


def test_finder_exception_reads_unavailable(monkeypatch):
    def boom(name, *a, **k):
        raise ValueError("bad spec")
    monkeypatch.setattr(live_backends.importlib.util, "find_spec", boom)
    assert _imports_ok("faster_whisper") is False


def test_loader_failure_names_the_backend(fake_site, monkeypatch):
    class Broken:
        label = "brokenbackend"

        def load(self, ctx):
            importlib.import_module("brk_oserror")
    monkeypatch.setitem(live_backends.LIVE_BACKENDS, "broken", Broken())
    t = live_asr.LiveTranscriber(backend="broken")
    with pytest.raises(RuntimeError, match=r"brokenbackend backend failed to load: OSError: libcudnn"):
        t._load_asr_model()


def test_import_does_not_pull_heavy_packages():
    heavy = ("torch", "transformers", "pyannote.audio", "qwen_asr",
             "faster_whisper", "ctranslate2", "nemo", "vosk")
    code = ("import sys, live_asr, live_backends; "
            f"print([m for m in {heavy!r} if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                         text=True, timeout=120, check=True)
    assert out.stdout.strip().splitlines()[-1] == "[]"

import pytest

import demo
import native_picker


@pytest.fixture(autouse=True)
def _demo_mode_off(monkeypatch):
    monkeypatch.setenv(demo.ENV_DEMO, "0")


@pytest.fixture(autouse=True)
def _no_desktop_dialogs(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] != "test_native_picker":
        monkeypatch.setattr(native_picker, "_run_dialog", lambda argv: None)

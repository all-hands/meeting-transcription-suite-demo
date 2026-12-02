import subprocess
from types import SimpleNamespace

import pytest

import native_picker as np_


@pytest.fixture(autouse=True)
def _fresh_caches():
    np_._dialog_env.cache_clear()
    np_.available.cache_clear()
    yield
    np_._dialog_env.cache_clear()
    np_.available.cache_clear()


def _no_display(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


def test_session_vars_come_from_the_user_manager_when_missing(monkeypatch):
    _no_display(monkeypatch)
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        if argv[:2] == ["systemctl", "--user"]:
            return SimpleNamespace(stdout="WAYLAND_DISPLAY=wayland-0\nPATH=/x\n",
                                   returncode=0)
        return SimpleNamespace(stdout="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    env = np_._dialog_env()
    assert env["WAYLAND_DISPLAY"] == "wayland-0"
    assert env.get("PATH") != "/x"


def test_no_reachable_session_means_no_picker(monkeypatch):
    _no_display(monkeypatch)
    probed = []

    def fake_run(argv, **kw):
        probed.append(argv[0])
        return SimpleNamespace(stdout="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert np_.available() is False
    assert np_.pick_file() is None
    assert "kdialog" not in probed and "zenity" not in probed


def test_a_crashing_helper_does_not_count_as_available(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")

    def fake_run(argv, **kw):
        if argv[0] == "zenity":
            raise FileNotFoundError
        return SimpleNamespace(stdout="", returncode=-6)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert np_.available() is False


def test_dialogs_run_with_the_session_environment(monkeypatch):
    _no_display(monkeypatch)
    seen = {}

    def fake_run(argv, **kw):
        if argv[0] == "systemctl":
            return SimpleNamespace(stdout="DISPLAY=:0\n", returncode=0)
        seen["env"] = kw.get("env")
        return SimpleNamespace(stdout="/srv/u/a.wav\n", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert np_.pick_file() == "/srv/u/a.wav"
    assert seen["env"]["DISPLAY"] == ":0"

from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path

from format_converter import INPUT_EXTENSIONS

FILTER_AUDIO      = "audio"
FILTER_TRANSCRIPT = "transcript"
FILTER_ALL        = "all"
_FILE_FILTERS: dict[str, list[tuple[str, list[str]]]] = {
    FILTER_AUDIO: [
        ("Audio files", ["*.wav", "*.flac", "*.mp3", "*.ogg",
                         "*.aiff", "*.m4a", "*.wma", "*.opus"]),
        ("Video files", ["*.mp4", "*.mkv", "*.avi", "*.mov", "*.wmv",
                         "*.webm", "*.m4v", "*.flv", "*.mpeg", "*.mpg"]),
        ("All files",   ["*"]),
    ],
    FILTER_TRANSCRIPT: [
        ("Transcripts", [f"*{ext}" for ext in INPUT_EXTENSIONS]),
        ("All files",   ["*"]),
    ],
    FILTER_ALL: [
        ("All files",   ["*"]),
    ],
}

AUDIO_MEDIA_EXTS = [
    pat.lstrip("*").lstrip(".").upper()
    for _, pats in _FILE_FILTERS[FILTER_AUDIO] for pat in pats if pat != "*"
]

_DIALOG_TITLES = {
    FILTER_AUDIO:      "Select audio/video file",
    FILTER_TRANSCRIPT: "Select transcript file",
    FILTER_ALL:        "Select file",
}


def _kdialog_filter(filter_type: str) -> str:
    entries = _FILE_FILTERS.get(filter_type, _FILE_FILTERS[FILTER_AUDIO])
    return "\n".join(
        f"{desc} ({' '.join(globs)})|{' '.join(globs)}"
        for desc, globs in entries
    )


def _zenity_filter_args(filter_type: str) -> list[str]:
    entries = _FILE_FILTERS.get(filter_type, _FILE_FILTERS[FILTER_AUDIO])
    return [
        f"--file-filter={desc} ({' '.join(globs)}) | {' '.join(globs)}"
        for desc, globs in entries
    ]


_SESSION_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR",
                 "XDG_CURRENT_DESKTOP", "DBUS_SESSION_BUS_ADDRESS")


@functools.lru_cache(maxsize=1)
def _dialog_env() -> dict[str, str] | None:
    env = dict(os.environ)
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        try:
            out = subprocess.run(["systemctl", "--user", "show-environment"],
                                 capture_output=True, text=True, timeout=3).stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            out = ""
        for line in out.splitlines():
            name, sep, value = line.partition("=")
            if sep and name in _SESSION_VARS and not env.get(name):
                env[name] = value
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        return None
    return env


def _run_dialog(argv: list[str]) -> str | None:
    env = _dialog_env()
    if env is None:
        return None
    try:
        result = subprocess.run(argv, capture_output=True, text=True,
                                timeout=120, env=env)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None

DIALOG_CMDS = ("kdialog", "zenity")
KDIALOG_CMD, ZENITY_CMD = DIALOG_CMDS


@functools.lru_cache(maxsize=1)
def available() -> bool:
    env = _dialog_env()
    if env is None:
        return False
    for cmd in DIALOG_CMDS:
        try:
            probe = subprocess.run([cmd, "--version"], capture_output=True,
                                   timeout=3, env=env)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return True
    return False


def _pick_file_kdialog(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> str | None:
    out = _run_dialog([
        KDIALOG_CMD,
        "--getopenfilename", start_dir or str(Path.home()),
        _kdialog_filter(filter_type),
        "--title", _DIALOG_TITLES.get(filter_type, "Select file"),
    ])
    path = (out or "").strip()
    return path or None


def _pick_file_zenity(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> str | None:
    cmd = [
        ZENITY_CMD, "--file-selection",
        f"--title={_DIALOG_TITLES.get(filter_type, 'Select file')}",
        *_zenity_filter_args(filter_type),
    ]
    if start_dir:
        cmd.append(f"--filename={start_dir}/")
    path = (_run_dialog(cmd) or "").strip()
    return path or None


def pick_file(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> str | None:
    path = _pick_file_kdialog(start_dir, filter_type=filter_type)
    if path:
        return path
    return _pick_file_zenity(start_dir, filter_type=filter_type)


def _pick_files_kdialog(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> list[str]:
    out = _run_dialog([
        KDIALOG_CMD,
        "--getopenfilename", start_dir or str(Path.home()),
        _kdialog_filter(filter_type),
        "--title", _DIALOG_TITLES.get(filter_type, "Select files"),
        "--multiple", "--separate-output",
    ])
    return [p for p in (out or "").splitlines() if p.strip()]


def _pick_files_zenity(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> list[str]:
    cmd = [
        ZENITY_CMD, "--file-selection", "--multiple", "--separator=\n",
        f"--title={_DIALOG_TITLES.get(filter_type, 'Select files')}",
        *_zenity_filter_args(filter_type),
    ]
    if start_dir:
        cmd.append(f"--filename={start_dir}/")
    return [p for p in (_run_dialog(cmd) or "").splitlines() if p.strip()]


def pick_files(start_dir: str = "", filter_type: str = FILTER_AUDIO) -> list[str]:
    paths = _pick_files_kdialog(start_dir, filter_type=filter_type)
    if paths:
        return paths
    return _pick_files_zenity(start_dir, filter_type=filter_type)


def _pick_dir_kdialog(start_dir: str = "") -> str | None:
    out = _run_dialog([
        KDIALOG_CMD, "--getexistingdirectory", start_dir or str(Path.home()),
        "--title", "Select output directory",
    ])
    path = (out or "").strip()
    return path or None


def _pick_dir_zenity(start_dir: str = "") -> str | None:
    cmd = [ZENITY_CMD, "--file-selection", "--directory", "--title=Select output directory"]
    if start_dir:
        cmd.append(f"--filename={start_dir}/")
    path = (_run_dialog(cmd) or "").strip()
    return path or None


def pick_dir(start_dir: str = "") -> str | None:
    path = _pick_dir_kdialog(start_dir)
    if path:
        return path
    return _pick_dir_zenity(start_dir)

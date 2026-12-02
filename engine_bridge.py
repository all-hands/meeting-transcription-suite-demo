from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).parent / "engine"

MODULE_POLISH = "polish"
MODULE_CONDENSE = "condense"
MODULE_DIARIZATION_CLEANUP = "diarization_cleanup"


def ensure_path() -> None:
    p = str(ENGINE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def fresh(name: str):
    ensure_path()
    mod = sys.modules.get(name)
    return importlib.reload(mod) if mod is not None else importlib.import_module(name)


def available(name: str) -> bool:
    ensure_path()
    return importlib.util.find_spec(name) is not None


def require_engine(title: str, icon: str = "") -> None:
    if ENGINE_DIR.is_dir():
        return
    import streamlit as st
    st.set_page_config(
        page_title=title,
        page_icon=icon or "🎙",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.error(
        f"This page needs the **engine** folder at `{ENGINE_DIR}` (it "
        "provides the transcription CLI and the polish / condense / "
        "cleanup libraries). It ships inside this repository, so the "
        "checkout looks incomplete — restore the folder (for example "
        "`git checkout -- engine`), then reload."
    )
    st.stop()

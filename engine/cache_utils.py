from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import platformdirs


def user_cache_root() -> Path:
    return Path(platformdirs.user_cache_dir("transcribe_meeting"))


def pipeline_cache_dir(pipeline: str) -> Path:
    return user_cache_root() / pipeline


def cache_key(prompt_version: str, **fields: Any) -> str:
    payload = json.dumps(
        {"prompt": prompt_version, **fields},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cache_get(directory: Path, key: str) -> Optional[str]:
    path = directory / f"{key}.txt"
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return text if text.strip() else None


def cache_put(directory: Path, key: str, text: str) -> None:
    tmp = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{key}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, directory / f"{key}.txt")
        tmp = None
    except OSError:
        pass
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass

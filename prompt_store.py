from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import platformdirs

from model_catalog import TIMESTAMP_FMT_COMPACT
from display_formats import exc_str

APP_NAME = "transcribe_meeting"
SHIPPED_PROMPTS_FILE = Path(__file__).parent / "config" / "analysis_prompts.json"
CONFIG_DIR = Path(platformdirs.user_config_dir(APP_NAME))
PROMPTS_FILE = CONFIG_DIR / "analysis_prompts.json"
PROMPT_BUILTIN = "builtin"
PROMPT_CUSTOM = "custom"
STORE_BUILTIN = "builtin_prompts"
STORE_CUSTOM = "custom_prompts"
PROMPT_CUSTOM_ID_PREFIX = f"{PROMPT_CUSTOM}_"
PROMPT_KEY_ID = "id"
PROMPT_KEY_NAME = "name"
PROMPT_KEY_ICON = "icon"
PROMPT_KEY_PROMPT = "prompt"
PROMPT_KEY_CREATED = "created"
PROMPT_KEY_TYPE = "type"

_warn_hook = None


def set_warn_hook(fn) -> None:
    global _warn_hook
    _warn_hook = fn


def _read_store(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise json.JSONDecodeError("top level is not an object", "", 0)
        return data
    except (json.JSONDecodeError, OSError) as exc:
        if _warn_hook is not None:
            _warn_hook(
                f"Could not parse `{path.name}` ({exc_str(exc)}) — starting "
                "from empty prompt set. Fix or delete the file to restore it."
            )
        return {}


def load_prompts() -> dict:
    shipped = _read_store(SHIPPED_PROMPTS_FILE) or {}
    user = _read_store(PROMPTS_FILE)
    custom_src = shipped if user is None else user
    return {STORE_BUILTIN: list(shipped.get(STORE_BUILTIN, [])),
            STORE_CUSTOM: list(custom_src.get(STORE_CUSTOM, []))}


def save_prompts(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    body = json.dumps({STORE_CUSTOM: data.get(STORE_CUSTOM, [])},
                      indent=2, ensure_ascii=False)
    fd, tmp = tempfile.mkstemp(dir=CONFIG_DIR, prefix=".prompts.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp, PROMPTS_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def get_all_prompts() -> list[dict]:
    data = load_prompts()
    all_prompts = []
    for p in data.get(STORE_BUILTIN, []):
        all_prompts.append({**p, PROMPT_KEY_TYPE: PROMPT_BUILTIN})
    for p in data.get(STORE_CUSTOM, []):
        all_prompts.append({**p, PROMPT_KEY_TYPE: PROMPT_CUSTOM})
    return all_prompts


ADD_PROMPT_PARAM_ICON = "icon"

def add_custom_prompt(name: str, prompt: str, icon: str = "✏️") -> None:
    data = load_prompts()
    new_prompt = {
        PROMPT_KEY_ID: f"{PROMPT_CUSTOM_ID_PREFIX}{datetime.now().strftime(TIMESTAMP_FMT_COMPACT)}",
        PROMPT_KEY_NAME: name,
        PROMPT_KEY_ICON: icon,
        PROMPT_KEY_PROMPT: prompt,
        PROMPT_KEY_CREATED: datetime.now().isoformat(),
    }
    data[STORE_CUSTOM].append(new_prompt)
    save_prompts(data)


def delete_custom_prompt(prompt_id: str) -> None:
    data = load_prompts()
    data[STORE_CUSTOM] = [p for p in data[STORE_CUSTOM] if p[PROMPT_KEY_ID] != prompt_id]
    save_prompts(data)


def update_custom_prompt(prompt_id: str, name: str, prompt: str, icon: str) -> None:
    data = load_prompts()
    for p in data[STORE_CUSTOM]:
        if p[PROMPT_KEY_ID] == prompt_id:
            p[PROMPT_KEY_NAME] = name
            p[PROMPT_KEY_PROMPT] = prompt
            p[PROMPT_KEY_ICON] = icon
            break
    save_prompts(data)

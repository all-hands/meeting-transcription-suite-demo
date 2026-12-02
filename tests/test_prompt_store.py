from pathlib import Path

import pytest

import prompt_store as ps

REPO = Path(__file__).resolve().parent.parent


def test_user_store_is_in_the_user_config_dir_and_builtins_ship_in_repo():
    import platformdirs
    assert ps.CONFIG_DIR == Path(platformdirs.user_config_dir("transcribe_meeting"))
    assert ps.PROMPTS_FILE == ps.CONFIG_DIR / "analysis_prompts.json"
    assert ps.SHIPPED_PROMPTS_FILE == REPO / "config" / "analysis_prompts.json"
    assert ps.SHIPPED_PROMPTS_FILE.is_file()
    import engine_bridge
    engine_bridge.ensure_path()
    import cache_utils
    assert cache_utils.user_cache_root().name == ps.APP_NAME


def test_builtin_prompts_load_with_complete_records():
    prompts = ps.get_all_prompts()
    builtin = [p for p in prompts if p[ps.PROMPT_KEY_TYPE] == ps.PROMPT_BUILTIN]
    assert builtin, "shipped config must carry built-in prompts"
    ids = [p[ps.PROMPT_KEY_ID] for p in builtin]
    assert len(ids) == len(set(ids))
    for p in builtin:
        assert p[ps.PROMPT_KEY_NAME] and p[ps.PROMPT_KEY_PROMPT]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(ps, "PROMPTS_FILE", tmp_path / "cfg" / "p.json")
    monkeypatch.setattr(ps, "SHIPPED_PROMPTS_FILE", tmp_path / "ship" / "p.json")
    monkeypatch.setattr(ps, "_warn_hook", None)
    return ps.PROMPTS_FILE


@pytest.fixture
def shipped(store):
    import json
    path = ps.SHIPPED_PROMPTS_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        ps.STORE_BUILTIN: [{ps.PROMPT_KEY_ID: "b1", ps.PROMPT_KEY_NAME: "B",
                            ps.PROMPT_KEY_ICON: "I", ps.PROMPT_KEY_PROMPT: "p"}],
        ps.STORE_CUSTOM: [{ps.PROMPT_KEY_ID: "custom_old", ps.PROMPT_KEY_NAME: "Old",
                           ps.PROMPT_KEY_ICON: "I", ps.PROMPT_KEY_PROMPT: "q"}],
    }), encoding="utf-8")
    return path


def test_missing_store_is_empty_and_custom_crud_round_trips(store):
    assert ps.load_prompts() == {ps.STORE_BUILTIN: [], ps.STORE_CUSTOM: []}
    ps.add_custom_prompt("Mine", "Summarise {text}", icon="X")
    (rec,) = ps.get_all_prompts()
    assert rec[ps.PROMPT_KEY_TYPE] == ps.PROMPT_CUSTOM
    assert rec[ps.PROMPT_KEY_ID].startswith(ps.PROMPT_CUSTOM_ID_PREFIX)

    ps.update_custom_prompt(rec[ps.PROMPT_KEY_ID], "Renamed", "New body", "Y")
    (rec2,) = ps.get_all_prompts()
    assert (rec2[ps.PROMPT_KEY_NAME], rec2[ps.PROMPT_KEY_PROMPT],
            rec2[ps.PROMPT_KEY_ICON]) == ("Renamed", "New body", "Y")

    ps.delete_custom_prompt(rec[ps.PROMPT_KEY_ID])
    assert ps.get_all_prompts() == []


def test_corrupt_store_degrades_to_empty_and_warns_once(store):
    store.parent.mkdir(parents=True)
    store.write_text("{not json", encoding="utf-8")
    seen = []
    ps.set_warn_hook(seen.append)
    assert ps.load_prompts() == {ps.STORE_BUILTIN: [], ps.STORE_CUSTOM: []}
    assert len(seen) == 1 and store.name in seen[0]


def test_reads_fall_back_to_the_shipped_file_without_a_user_store(shipped, store):
    assert not store.exists()
    ids = [p[ps.PROMPT_KEY_ID] for p in ps.get_all_prompts()]
    assert ids == ["b1", "custom_old"]


def test_the_shipped_file_is_never_written(shipped, store):
    before = shipped.read_bytes()
    mtime = shipped.stat().st_mtime_ns
    ps.add_custom_prompt("Mine", "Summarise", icon="X")
    ps.update_custom_prompt("custom_old", "Old2", "q2", "Y")
    ps.delete_custom_prompt("custom_old")
    assert shipped.read_bytes() == before and shipped.stat().st_mtime_ns == mtime
    assert store.is_file()
    prompts = ps.get_all_prompts()
    assert [p[ps.PROMPT_KEY_ID] for p in prompts if p[ps.PROMPT_KEY_TYPE]
            == ps.PROMPT_BUILTIN] == ["b1"]
    assert [p[ps.PROMPT_KEY_NAME] for p in prompts if p[ps.PROMPT_KEY_TYPE]
            == ps.PROMPT_CUSTOM] == ["Mine"]
    assert [p.name for p in store.parent.iterdir()] == [store.name]


def test_an_empty_user_store_hides_the_shipped_custom_list(shipped, store):
    ps.delete_custom_prompt("custom_old")
    assert [p[ps.PROMPT_KEY_ID] for p in ps.get_all_prompts()] == ["b1"]

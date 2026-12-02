from __future__ import annotations

import pytest

import engine_bridge

engine_bridge.ensure_path()


@pytest.fixture
def polish(tmp_path, monkeypatch):
    import polish as mod
    monkeypatch.setattr(mod, "_CACHE_DIR", tmp_path / "polish")
    monkeypatch.setattr(mod, "_punct_only", lambda t, language=None: t)
    return mod


def _chat_by_key(**kw):
    if kw["api_key"] == "BADKEY":
        raise RuntimeError("401 invalid key")
    if kw["api_key"] == "EMPTY":
        return ""
    return "Polished by LLM."


def test_failed_llm_polish_is_not_cached_for_the_next_session(polish, monkeypatch):
    monkeypatch.setattr(polish, "provider_chat", _chat_by_key)
    a = polish.polish_text("hello hello world", level="llm",
                           provider="anthropic", api_key="BADKEY")
    assert a == "hello world"
    assert not list(polish._CACHE_DIR.glob("*.txt"))
    b = polish.polish_text("hello hello world", level="llm",
                           provider="anthropic", api_key="GOODKEY")
    assert b == "Polished by LLM."
    assert len(list(polish._CACHE_DIR.glob("*.txt"))) == 1
    monkeypatch.setattr(polish, "provider_chat",
                        lambda **kw: pytest.fail("cache miss"))
    assert polish.polish_text("hello hello world", level="llm",
                              provider="anthropic", api_key="X") == b


def test_empty_llm_polish_falls_back_and_is_not_cached(polish, monkeypatch):
    monkeypatch.setattr(polish, "provider_chat", _chat_by_key)
    out = polish.polish_text("so so this works", level="llm",
                             provider="openai", api_key="EMPTY")
    assert out == "so this works"
    assert not list(polish._CACHE_DIR.glob("*.txt"))


def test_lower_tiers_still_cache(polish):
    out = polish.polish_text("but but yes", level="punct+dedup")
    assert out == "but yes"
    assert len(list(polish._CACHE_DIR.glob("*.txt"))) == 1


def test_empty_cache_entry_is_a_miss(tmp_path):
    import cache_utils
    cache_utils.cache_put(tmp_path, "k", "")
    assert cache_utils.cache_get(tmp_path, "k") is None
    cache_utils.cache_put(tmp_path, "k", "text")
    assert cache_utils.cache_get(tmp_path, "k") == "text"


def test_cache_put_is_atomic_and_leaves_no_temp_files(tmp_path):
    import cache_utils
    cache_utils.cache_put(tmp_path, "k", "first")
    cache_utils.cache_put(tmp_path, "k", "second")
    assert [p.name for p in tmp_path.iterdir()] == ["k.txt"]
    assert cache_utils.cache_get(tmp_path, "k") == "second"


@pytest.fixture
def condense(tmp_path, monkeypatch):
    import condense as mod
    monkeypatch.setattr(mod, "_CACHE_DIR", tmp_path / "condense")
    return mod


def _segs():
    from transcript_formats import Segment
    return [Segment(start=0, end=3, text="we ship on friday", speaker="A")]


@pytest.mark.parametrize("key", ["BADKEY", "EMPTY"])
def test_condense_error_or_empty_chunk_is_not_cached(condense, monkeypatch, key):
    monkeypatch.setattr(condense, "provider_chat", _chat_by_key)
    out = condense.condense_transcript(_segs(), provider="anthropic", api_key=key)
    assert "[ERROR processing chunk 1:" in out
    good = condense.condense_transcript(_segs(), provider="anthropic",
                                        api_key="GOODKEY")
    assert "Polished by LLM." in good and "ERROR" not in good


def test_polish_key_carries_language_so_languages_do_not_collide(polish):
    en = polish._polish_cache_key("but but yes", "punct+dedup", "x", None, "en")
    fr = polish._polish_cache_key("but but yes", "punct+dedup", "x", None, "fr")
    assert en != fr
    polish.polish_text("but but yes", level="punct+dedup", language="en")
    polish.polish_text("but but yes", level="punct+dedup", language="fr")
    assert len(list(polish._CACHE_DIR.glob("*.txt"))) == 2


def test_polish_key_is_stable_for_identical_inputs(polish):
    args = ("so so this works", "llm", "anthropic", "claude-x", "en")
    assert polish._polish_cache_key(*args) == polish._polish_cache_key(*args)
    lower = polish._polish_cache_key("a", "punct", "anthropic", "m1", None)
    assert lower == polish._polish_cache_key("a", "punct", "openai", "m2", None)


def test_lower_tier_repeat_is_served_from_cache(polish, monkeypatch):
    first = polish.polish_text("but but yes", level="punct+dedup", language="en")
    monkeypatch.setattr(polish, "_punct_only",
                        lambda t, language=None: pytest.fail("cache miss"))
    assert polish.polish_text("but but yes", level="punct+dedup",
                              language="en") == first


def test_polish_segments_reads_each_cached_segment_once(polish, monkeypatch):
    from transcript_formats import Segment
    segs = [Segment(start=0, end=1, text="but but yes", speaker="A"),
            Segment(start=1, end=2, text="so so no", speaker="B")]
    polish.polish_segments(segs, level="punct+dedup", language="en")

    reads = []
    real_get = polish.cache_get

    def counting_get(dir_, key):
        reads.append(key)
        return real_get(dir_, key)

    monkeypatch.setattr(polish, "cache_get", counting_get)
    hits = []
    out = polish.polish_segments(
        segs, level="punct+dedup", language="en",
        progress_cb=lambda done, total, cache_hits: hits.append(cache_hits))
    assert [s.text for s in out] == ["but yes", "so no"]
    assert len(reads) == 2
    assert hits[-1] == 2

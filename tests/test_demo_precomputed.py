from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import demo
import engine_bridge
import llm_widgets
from format_converter import JSON_FORMAT, loads as fc_loads
from llm_compare import (CMP_KEY_MODEL, CMP_KEY_PROVIDER, DEFAULT_COMPARE_LINEUP,
                         compare_lineup)

engine_bridge.ensure_path()
from condense import AGGRESSIVENESS_LEVELS, PROCESSING_MODES  # noqa: E402
from polish import LEVEL_OFF, POLISH_LEVELS  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PAGES = REPO / "pages"
TIMEOUT = 120


@pytest.fixture
def demo_on(monkeypatch, tmp_path):
    monkeypatch.setenv(demo.ENV_DEMO, "1")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def no_network(monkeypatch):
    def _refuse(self, address, *a, **k):
        raise AssertionError(f"demo mode opened a connection to {address!r}")
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)


def _source_rows() -> list[dict]:
    return json.loads(demo.DEMO_DIARIZED.read_text(encoding="utf-8"))


def _all_text(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "info", "warning", "error", "success", "caption",
                 "title", "subheader", "code", "metric"):
        parts += [str(getattr(e, "value", "")) for e in getattr(at, kind)]
    parts += [str(e.label) for e in at.metric]
    return "\n".join(parts)


@pytest.mark.parametrize("name", sorted(demo.PRECOMPUTED_PAGES.values()))
def test_fixture_names_the_fictional_diarized_transcript(name):
    fixture = demo.precomputed(name)
    assert fixture[demo.FIX_KEY_SOURCE] == demo.DEMO_DIARIZED.name
    assert demo.precomputed_for(name, demo.DEMO_DIARIZED) == fixture
    assert fixture[demo.FIX_KEY_MADE_WITH]


@pytest.mark.parametrize("name", sorted(demo.PRECOMPUTED_PAGES.values()))
def test_fixture_is_not_replayed_for_another_transcript(name, tmp_path):
    other = tmp_path / demo.DEMO_DIARIZED.name
    other.write_text(demo.DEMO_TRANSCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    assert demo.precomputed_for(name, other) is None
    assert demo.precomputed_for(name, tmp_path / "missing.json") is None


def _polish_runs():
    fixture = demo.precomputed("polish")
    runs = list(fixture[demo.FIX_KEY_SINGLE].values())
    runs += fixture[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SLOTS]
    return fixture, runs


def test_polish_fixture_has_polish_segments_shape():
    fixture, runs = _polish_runs()
    assert set(fixture[demo.FIX_KEY_SINGLE]) == set(POLISH_LEVELS) - {LEVEL_OFF}
    src = fc_loads(json.dumps(_source_rows()), JSON_FORMAT)
    for run in runs:
        segs = fc_loads(json.dumps(run[demo.FIX_KEY_SEGMENTS]), JSON_FORMAT)
        assert [(s.start, s.end, s.speaker) for s in segs] == \
            [(s.start, s.end, s.speaker) for s in src]
        assert all(s.text.strip() for s in segs)
        assert run[demo.FIX_KEY_ELAPSED] > 0


def test_polish_fixture_dedup_collapses_the_hallucination():
    single = demo.precomputed("polish")[demo.FIX_KEY_SINGLE]
    assert single["punct"][demo.FIX_KEY_SEGMENTS][-1]["text"].lower().count("you") > 1
    assert single["punct+dedup"][demo.FIX_KEY_SEGMENTS][-1]["text"] == "You."


def _slot_ids(slots):
    return [(s[demo.FIX_KEY_PROVIDER], s[demo.FIX_KEY_MODEL]) for s in slots]


def _lineup_ids(lineup):
    return [(c[CMP_KEY_PROVIDER], c[CMP_KEY_MODEL]) for c in lineup]


def test_compare_fixtures_follow_the_pages_default_lineups():
    polish_slots = demo.precomputed("polish")[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SLOTS]
    condense_slots = demo.precomputed("condense")[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SLOTS]
    assert _slot_ids(polish_slots) == _lineup_ids(compare_lineup(llm_widgets.PROVIDER_OLLAMA))
    assert _slot_ids(condense_slots) == _lineup_ids(compare_lineup(llm_widgets.PROVIDER_ANTHROPIC))


def test_condense_fixture_covers_every_option_set():
    fixture = demo.precomputed("condense")
    expected = {demo.condense_key(m, a, ts) for m in PROCESSING_MODES
                for a in AGGRESSIVENESS_LEVELS for ts in (True, False)}
    assert set(fixture[demo.FIX_KEY_SINGLE]) == expected
    ts_ref = re.compile(r"\[\d\d:\d\d - \d\d:\d\d\]")
    for key, run in fixture[demo.FIX_KEY_SINGLE].items():
        text = run[demo.FIX_KEY_TEXT]
        if key.startswith("chronological"):
            assert text.startswith("### Part 1\n") and text.count("### ") == 1
        else:
            speakers = list(dict.fromkeys(r["speaker"] for r in _source_rows()))
            assert re.findall(r"^### (\S+) \(Part \d\)$", text, re.M) == speakers
        assert bool(ts_ref.search(text)) == key.endswith("|ts")
    assert fixture[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SETTINGS] in expected


def test_summary_fixture_answers_every_builtin_prompt():
    builtin = json.loads((REPO / "config" / "analysis_prompts.json").read_text(encoding="utf-8"))
    ids = {p["id"] for p in builtin["builtin_prompts"]}
    results = demo.precomputed("summary")[demo.FIX_KEY_RESULTS]
    assert set(results) == ids
    assert all(text.strip() for text in results.values())


def test_demo_ollama_models_cover_the_fixtures_and_lineups():
    named = {m for _p, m in _lineup_ids(DEFAULT_COMPARE_LINEUP)}
    named.add(llm_widgets.PROVIDER_DEFAULT_MODEL[llm_widgets.PROVIDER_OLLAMA])
    assert named <= set(demo.DEMO_OLLAMA_MODELS)


def _page(name: str) -> AppTest:
    return AppTest.from_file(str(PAGES / name), default_timeout=TIMEOUT)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _assert_notice(at: AppTest):
    assert any("Precomputed" in c.value and "LLM" in c.value for c in at.caption)


def test_polish_replays_every_level_and_the_comparison(demo_on, no_network):
    single = demo.precomputed("polish")[demo.FIX_KEY_SINGLE]
    at = _page("7_Polish.py").run()
    assert not at.exception, [e.value for e in at.exception]
    _assert_notice(at)
    assert not any("off in the demo" in w.value for w in at.warning)
    for level in single:
        at.radio(key="single_level").set_value(level).run()
        _button(at, "Run polish").click().run()
        assert not at.exception, [e.value for e in at.exception]
        polished = "\n".join(c.value for c in at.code)
        assert single[level][demo.FIX_KEY_SEGMENTS][-1]["text"] in polished
        assert any("segments polished" in s.value and demo.ILLUSTRATIVE_TIME in s.value
                   for s in at.success)

    at.radio(key="polish_mode").set_value("Compare 4 models").run()
    _button(at, "Run 4-way comparison").click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = _all_text(at)
    assert "Comparison" in text and "gemma2:9b" in text
    assert len(at.metric) == 4 and "diff-ins" in text
    assert all(demo.ILLUSTRATIVE_TIME in str(m.value) for m in at.metric)


def test_condense_replays_single_and_compare(demo_on, no_network):
    fixture = demo.precomputed("condense")
    at = _page("8_Condense.py").run()
    assert not at.exception, [e.value for e in at.exception]
    _assert_notice(at)
    _button(at, "Run Condensation").click().run()
    assert not at.exception, [e.value for e in at.exception]
    key = demo.condense_key("chronological", "standard", True)
    stored = fixture[demo.FIX_KEY_SINGLE][key][demo.FIX_KEY_TEXT]
    assert stored.strip() in [m.value.strip() for m in at.markdown]
    assert any("fluff removed" in i.value for i in at.info)

    mode = next(r for r in at.radio if r.label == "Run Mode")
    mode.set_value("Compare 4 models").run()
    _button(at, "Run Comparison").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert sum("fluff removed" in s.value and demo.ILLUSTRATIVE_TIME in s.value
               for s in at.success) == 4
    assert "anthropic:claude-haiku-5-5" in _all_text(at)


def test_summary_replays_every_builtin_prompt(demo_on, no_network):
    results = demo.precomputed("summary")[demo.FIX_KEY_RESULTS]
    at = _page("9_Transcript_Summary.py").run()
    assert not at.exception, [e.value for e in at.exception]
    _assert_notice(at)
    picker = next(m for m in at.multiselect if m.label == "Choose analysis prompts")
    picker.set_value(list(picker.options)).run()
    _button(at, "🚀 Generate Analysis").click().run()
    assert not at.exception, [e.value for e in at.exception]
    shown = [m.value for m in at.markdown]
    for text in results.values():
        assert text in shown
    save = _button(at, "💾 Save Prompt")
    assert save.disabled


def test_cloud_backend_takes_no_key_in_the_demo(demo_on, no_network):
    at = _page("9_Transcript_Summary.py").run()
    at.radio(key="llm_backend").set_value("Anthropic API").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [t for t in at.text_input if "Key" in t.label]
    assert not _button(at, "🚀 Generate Analysis").disabled


@pytest.mark.parametrize("script, button, name", [
    ("7_Polish.py", "Run polish", "polish"),
    ("8_Condense.py", "Run Condensation", "condense"),
    ("9_Transcript_Summary.py", "🚀 Generate Analysis", "summary"),
])
def test_another_transcript_has_no_replay(demo_on, no_network, script, button, name):
    at = _page(script).run()
    state_key = {"polish": "polish_path", "condense": "condense_path",
                 "summary": "summary_transcript_path"}[name]
    picked = Path(at.session_state[state_key])
    assert picked.name == demo.DEMO_DIARIZED.name and picked.is_relative_to(demo_on)
    assert not _button(at, button).disabled
    other = str(picked.with_name(demo.DEMO_TRANSCRIPT.name))
    input_key = "transcript_path_input" if name == "summary" else f"{state_key}_input"
    at.session_state[state_key] = other
    at.session_state[input_key] = other
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("precomputed results" in i.value for i in at.info)
    assert _button(at, button).disabled


def test_demo_off_keeps_keys_lists_and_notices(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert demo.precomputed_note("Polish") is None
    assert llm_widgets.missing_key_for(llm_widgets.PROVIDER_OPENAI) == "OPENAI_API_KEY"
    assert llm_widgets.missing_key_for(llm_widgets.PROVIDER_ANTHROPIC) is None
    assert llm_widgets.env_key("ANTHROPIC_API_KEY") == "sk-test"


def test_demo_on_needs_no_key_and_lists_nothing(demo_on, no_network, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert llm_widgets.missing_key_for(llm_widgets.PROVIDER_OPENAI) is None
    assert llm_widgets._live_ids(llm_widgets.PROVIDER_ANTHROPIC, "sk-test") == []
    assert llm_widgets.ollama_catalog() == (True, list(demo.DEMO_OLLAMA_MODELS))
    assert "fictional meeting" in demo.precomputed_note("Condense")


def test_demo_off_pages_show_no_precomputed_notice():
    at = _page("7_Polish.py").run()
    assert not at.exception
    assert not any("Precomputed" in c.value for c in at.caption)


CLI_TAGS = {"preprocess", "trim", "video", "output", "estimate", "diarization", "whisperx",
            "faster-whisper", "whisper", "parakeet", "canary", "canary-qwen", "granite",
            "moonshine", "voxtral"}


def test_transcription_runs_belong_to_the_recording_and_are_clean():
    import hashlib
    from model_catalog import CLI_BACKENDS
    fixture = demo.precomputed(demo.TRANSCRIBE_FIXTURE)
    assert fixture[demo.FIX_KEY_SOURCE_SHA256] == hashlib.sha256(
        demo.DEMO_AUDIO.read_bytes()).hexdigest()
    runs = fixture[demo.FIX_KEY_RUNS]
    assert demo.transcribe_key("faster_whisper", "tiny", False) in runs
    for key, run in runs.items():
        assert key == demo.transcribe_key(run[demo.FIX_KEY_BACKEND], run[demo.FIX_KEY_MODEL],
                                          run[demo.FIX_KEY_DIARIZED])
        assert run[demo.FIX_KEY_BACKEND] in CLI_BACKENDS
        assert run[demo.FIX_KEY_SEGMENTS], key
        assert all(s["text"].strip() for s in run[demo.FIX_KEY_SEGMENTS]), key
        if run[demo.FIX_KEY_DIARIZED]:
            assert all(s.get("speaker") for s in run[demo.FIX_KEY_SEGMENTS]), key
        log = run[demo.FIX_KEY_LOG]
        assert "exit code 0" in log, key
        assert not re.search(r"(^|[\s'\"(])/[\w.-]+/", log), key
        assert not re.search(r"\d\d:\d\d:\d\d|GeForce|RTX|Quadro|Tesla|cuda:\d|GB free", log), key
        assert set(re.findall(r"^\[([^\]]+)\]", log, re.M)) <= CLI_TAGS, key

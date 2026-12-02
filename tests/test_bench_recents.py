from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import widgets  # noqa: E402


class _FakeSt:
    def __init__(self):
        self.session_state = {}
        self.button_labels = []

    def divider(self):
        pass

    def caption(self, *args, **kwargs):
        pass

    def expander(self, label, expanded=False):
        return contextlib.nullcontext()

    def button(self, label, **kwargs):
        self.button_labels.append(label)
        return False


@pytest.fixture
def picker_listing(monkeypatch, tmp_path):
    fake = _FakeSt()
    monkeypatch.setattr(widgets, "st", fake)
    monkeypatch.setattr(widgets, "_BENCH_OUT", tmp_path)
    monkeypatch.setattr(widgets, "file_picker", lambda **kwargs: "")

    def run(names):
        for name in names:
            (tmp_path / name).write_text("x", encoding="utf-8")
        widgets.transcript_file_picker(state_key="transcript_path")
        return fake.button_labels

    return run


def test_recents_offer_transcripts_and_drop_logs_and_reports(picker_listing):
    labels = picker_listing([
        "run-a.log", "benchmark.md", "benchmark.csv",
        "run-a.txt", "run-a.srt", "run-a.json", "run-a.vtt",
        "run-a.dialogue", "run-a.dialog", "Notes.TXT", ".hidden.txt",
    ])
    assert sorted(labels) == sorted([
        "run-a.txt", "run-a.srt", "run-a.json", "run-a.vtt",
        "run-a.dialogue", "run-a.dialog", "Notes.TXT",
    ])


def test_recents_keep_the_listing_order_and_cap(monkeypatch, picker_listing, tmp_path):
    monkeypatch.setattr(widgets, "RECENTS_N", 2)
    for i, name in enumerate(["old.txt", "mid.srt", "new.json"]):
        path = tmp_path / name
        path.write_text("x", encoding="utf-8")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    labels = picker_listing(["noise.log"])
    assert labels == ["new.json", "mid.srt"]

import contextlib
import types

import pytest

import grid_search_lab as gsl


class _Rerun(Exception):
    pass


class _FakeSt:
    def __init__(self):
        self.session_state = {}

    def empty(self):
        return types.SimpleNamespace(caption=lambda *_: None, empty=lambda: None)

    def rerun(self):
        raise _Rerun

    def warning(self, *_a, **_k):
        pass

    def success(self, *_a, **_k):
        pass


@pytest.fixture
def flow(monkeypatch):
    released: list[int] = []
    monkeypatch.setattr(gsl, "st", _FakeSt())
    monkeypatch.setattr(gsl, "release_fw_models", lambda: released.append(1))
    monkeypatch.setattr(gsl, "grid_search_preset", lambda *a, **k: [{"x": 1}])

    @contextlib.contextmanager
    def fake_run(_label):
        yield types.SimpleNamespace(update=lambda *a, **k: None)

    monkeypatch.setattr(gsl, "progress_run", fake_run)
    monkeypatch.setattr(gsl, "score_or_error", lambda *a, **k: (None, None))

    def call(rerank):
        monkeypatch.setattr(gsl, "rerank_by_transcription", rerank)
        gsl.run_grid_flow(
            None, None, 16_000, [], {}, max_combinations=1, label="t",
            results_key="r", steps_key="s", preset_key="p", preset_name="n",
            rerank_ts={gsl.RR_KEY_LANGUAGE: "", gsl.RR_KEY_MODEL: "tiny"},
        )
    return call, released


def test_model_is_released_when_the_scoring_pass_ends(flow):
    call, released = flow
    with pytest.raises(_Rerun):
        call(lambda *a, **k: True)
    assert released == [1]


def test_model_is_released_when_the_scoring_pass_raises(flow):
    call, released = flow

    def boom(*a, **k):
        raise RuntimeError("engine died")
    with pytest.raises(RuntimeError):
        call(boom)
    assert released == [1]


def test_no_release_without_a_scoring_pass(monkeypatch, flow):
    _call, released = flow
    with pytest.raises(_Rerun):
        gsl.run_grid_flow(
            None, None, 16_000, [], {}, max_combinations=1, label="t",
            results_key="r", steps_key="s", preset_key="p", preset_name="n",
        )
    assert released == []

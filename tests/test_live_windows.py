import collections
import random
import threading

import numpy as np
import pytest

import live_asr
import live_backends
import live_windows
from live_asr import (DEDUP_TOLERANCE_S, LiveTranscriber, OVERLAP_FRACTION,
                      commit_words, overlap_cap_s)

SR = 16000
SCALE = 1e6


class FakeWords:
    label = "fake-words"

    def __init__(self, truth, jitter=0.0, seed=0, fragments=False):
        self.truth = truth
        self.jitter = jitter
        self.rng = random.Random(seed)
        self.fragments = fragments
        self.calls = []

    def load(self, ctx):
        pass

    def _j(self):
        return self.rng.uniform(-self.jitter, self.jitter) if self.jitter else 0.0

    def hear(self, audio):
        start = round(float(audio[0]) * SCALE) / SR
        dur = len(audio) / SR
        self.calls.append((start, dur))
        out = []
        for s, e, t in self.truth:
            if s >= start and e <= start + dur + 1e-9:
                a, b = s - start + self._j(), e - start + self._j()
                out.append((a, max(a, b), t))
            elif self.fragments:
                cs, ce = max(s, start), min(e, start + dur)
                if ce - cs > 0.05:
                    out.append((cs - start, ce - start, t + "~"))
        return out

    def transcribe_words(self, ctx, audio):
        return self.hear(audio)

    def transcribe(self, ctx, audio):
        return " ".join(t for _, _, t in self.hear(audio))


class FakeText:
    label = "fake-text"

    def __init__(self, truth):
        self.inner = FakeWords(truth)

    def load(self, ctx):
        pass

    def transcribe(self, ctx, audio):
        return self.inner.transcribe(ctx, audio)


def words(n, spacing=0.45, dur=0.32, t0=0.05):
    return [(t0 + i * spacing, t0 + i * spacing + dur, f"w{i}") for i in range(n)]


def run(backend, total_s, chunk=4.0, block_s=0.1, monkeypatch=None):
    monkeypatch.setitem(live_backends.LIVE_BACKENDS, "fake", backend)
    lt = LiveTranscriber(backend="fake", chunk_duration=chunk, vad_filter=False)
    lt.capture_sample_rate = SR
    lt.is_running = True
    th = threading.Thread(target=lt._transcribe_loop)
    th.start()
    n = int(round(total_s * SR))
    bs = int(round(block_s * SR))
    for i in range(0, n, bs):
        j = min(i + bs, n)
        lt.audio_queue.put((np.arange(i, j, dtype=np.float64) / SCALE).astype(np.float32))
    lt.is_running = False
    th.join(30)
    assert not th.is_alive()
    assert getattr(lt, live_asr.ATTR_ERROR_COUNT) == 0, getattr(lt, live_asr.ATTR_LAST_ERROR)
    return lt


def emitted(lt):
    return [t for s in lt.all_segments for t in s.text.split()]


def assert_exactly_once(lt, expected):
    got = emitted(lt)
    counts = collections.Counter(got)
    dup = sorted(t for t, c in counts.items() if c > 1)
    missing = [t for t in expected if counts[t] == 0]
    assert not dup and not missing, (dup, missing)
    assert got == expected


def assert_times_ok(lt):
    segs = lt.all_segments
    for s in segs:
        assert s.start <= s.end
    for a, b in zip(segs, segs[1:]):
        assert a.end <= b.start + 1e-9, (a, b)


def in_audio(truth, total_s):
    return [t for s, e, t in truth if e <= total_s]


@pytest.mark.parametrize("chunk", [2.0, 3.0, 4.0, 6.0, 10.0])
@pytest.mark.parametrize("spacing,dur", [(0.45, 0.32), (0.3, 0.25), (0.8, 0.6), (1.1, 0.9)])
def test_exact_times_no_duplicates_no_drops(monkeypatch, chunk, spacing, dur):
    if dur > overlap_cap_s(chunk, True):
        pytest.skip("word longer than the overlap cap")
    truth = words(int(38 / spacing), spacing, dur)
    lt = run(FakeWords(truth), 40.0, chunk=chunk, monkeypatch=monkeypatch)
    assert_exactly_once(lt, in_audio(truth, 40.0))
    assert_times_ok(lt)


def test_segments_bound_their_words(monkeypatch):
    truth = words(80)
    by_text = {t: (s, e) for s, e, t in truth}
    lt = run(FakeWords(truth), 40.0, monkeypatch=monkeypatch)
    for seg in lt.all_segments:
        ws = [by_text[t] for t in seg.text.split()]
        assert seg.start == pytest.approx(ws[0][0], abs=1e-3)
        assert seg.end == pytest.approx(ws[-1][1], abs=1e-3)


@pytest.mark.parametrize("stop_at", [5.5, 7.25, 8.0, 12.0, 13.3])
def test_tail_is_flushed_on_stop(monkeypatch, stop_at):
    truth = words(60)
    lt = run(FakeWords(truth), stop_at, monkeypatch=monkeypatch)
    assert_exactly_once(lt, in_audio(truth, stop_at))
    assert_times_ok(lt)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("chunk", [3.0, 4.0, 6.0])
def test_jitter_does_not_duplicate_or_drop(monkeypatch, seed, chunk):
    truth = words(120)
    lt = run(FakeWords(truth, jitter=0.1, seed=seed), 56.0, chunk=chunk,
             monkeypatch=monkeypatch)
    assert_exactly_once(lt, in_audio(truth, 56.0))
    assert_times_ok(lt)


def test_long_word_past_the_cap_is_kept_as_a_fragment_not_lost(monkeypatch):
    truth = words(30, spacing=1.1, dur=0.9)
    lt = run(FakeWords(truth, fragments=True), 30.0, chunk=2.0, monkeypatch=monkeypatch)
    stems = collections.Counter(t.rstrip("~") for t in emitted(lt))
    assert all(stems[t] >= 1 for t in in_audio(truth, 30.0))
    assert_times_ok(lt)


def test_edge_fragments_never_reach_the_transcript(monkeypatch):
    truth = words(80)
    lt = run(FakeWords(truth, fragments=True), 40.0, monkeypatch=monkeypatch)
    assert not [t for t in emitted(lt) if t.endswith("~")]
    assert_exactly_once(lt, in_audio(truth, 40.0))


def test_text_only_backends_get_disjoint_windows(monkeypatch):
    truth = words(40)
    fake = FakeText(truth)
    lt = run(fake, 20.0, chunk=4.0, monkeypatch=monkeypatch)
    calls = fake.inner.calls
    assert calls == [(0.0, 4.0), (4.0, 4.0), (8.0, 4.0), (12.0, 4.0), (16.0, 4.0)]
    assert [(s.start, s.end) for s in lt.all_segments] == [
        (c, c + d) for c, d in calls if any(c <= w[0] and w[1] <= c + d for w in truth)]
    assert len(emitted(lt)) == len(set(emitted(lt)))


@pytest.mark.parametrize("chunk", [2.0, 3.0, 4.0, 6.0, 10.0, 30.0])
def test_decode_cost_is_bounded(monkeypatch, chunk):
    fake = FakeWords(words(130))
    total = 60.0
    run(fake, total, chunk=chunk, monkeypatch=monkeypatch)
    decoded = sum(d for _, d in fake.calls)
    assert decoded / total <= 1 + OVERLAP_FRACTION + 0.01


def test_overlap_cap():
    assert overlap_cap_s(4.0, False) == 0.0
    assert overlap_cap_s(2.0, True) == pytest.approx(0.6)
    assert overlap_cap_s(30.0, True) == live_asr.DEFAULT_CHUNK_OVERLAP_S


def test_overlap_zero_restores_disjoint_plain_windows(monkeypatch):
    monkeypatch.setattr(live_windows, "DEFAULT_CHUNK_OVERLAP_S", 0.0)
    truth = words(40)
    fake = FakeWords(truth)
    run(fake, 20.0, monkeypatch=monkeypatch)
    assert fake.calls == [(0.0, 4.0), (4.0, 4.0), (8.0, 4.0), (12.0, 4.0), (16.0, 4.0)]


class TestCommitWords:
    W = [(1.0, 1.3, "a"), (1.4, 1.8, "b"), (2.0, 2.5, "c"), (2.6, 3.0, "d")]

    def test_first_window_holds_back_after_limit(self):
        assert commit_words(self.W, None, None, 2.55) == self.W[:3]

    def test_final_window_commits_all(self):
        assert commit_words(self.W, None, None, None) == self.W

    def test_dedup_tolerance(self):
        assert commit_words(self.W, 1.8 - DEDUP_TOLERANCE_S / 2, "b", None) == self.W[2:]

    def test_repeat_of_last_word_at_boundary_dropped(self):
        w = [(1.75, 2.2, "B."), (2.3, 2.6, "c")]
        assert commit_words(w, 1.8, "b", None) == w[1:]

    def test_genuine_repeat_after_boundary_kept(self):
        w = [(2.5, 2.9, "b"), (3.0, 3.3, "c")]
        assert commit_words(w, 1.8, "b", None) == w

    def test_hold_back_is_a_contiguous_prefix(self):
        w = [(1.0, 1.3, "a"), (1.4, 2.9, "long"), (2.0, 2.4, "c")]
        assert commit_words(w, None, None, 2.5) == w[:1]


class TestNextWindowStart:
    CAP = 1.0

    def nws(self, words=(), kept=(), committed_until=None, start=0.0, end=4.0,
            limit=None, cap=CAP):
        return live_windows.next_window_start(list(words), list(kept), committed_until,
                                              start, end, limit, cap)

    def test_committed_words_restart_a_tolerance_before_the_last_end(self):
        kept = [(1.0, 2.6, "x")]
        assert self.nws(kept=kept, cap=3.0) == pytest.approx(2.6 - DEDUP_TOLERANCE_S)

    def test_committed_restart_never_precedes_this_windows_start(self):
        kept = [(0.9, 1.0, "x")]
        assert self.nws(kept=kept, start=0.9, cap=4.0) == pytest.approx(0.9)

    def test_committed_restart_is_capped_at_overlap_cap_before_window_end(self):
        kept = [(1.0, 1.5, "x")]
        assert self.nws(kept=kept, cap=1.0) == pytest.approx(3.0)

    def test_committed_restart_never_passes_the_window_end(self):
        kept = [(3.5, 5.0, "x")]
        assert self.nws(kept=kept, cap=3.0) == pytest.approx(4.0)

    def test_nothing_committed_final_window_restarts_at_its_end(self):
        assert self.nws(words=[(0.5, 0.9, "a")], limit=None, cap=4.0) == pytest.approx(4.0)

    def test_nothing_committed_carries_from_the_hold_back_edge(self):
        assert self.nws(limit=3.5, cap=1.0) == pytest.approx(3.5)

    def test_nothing_committed_carries_from_an_earlier_held_word(self):
        words = [(0.5, 1.0, "a"), (3.2, 3.6, "b")]
        assert self.nws(words=words, limit=3.5, cap=4.0) == pytest.approx(0.5)
        assert self.nws(words=words, limit=3.5, cap=1.0) == pytest.approx(3.0)

    def test_words_already_behind_the_committed_end_do_not_hold(self):
        words = [(0.5, 0.9, "a"), (1.1, 1.5, "b")]
        assert self.nws(words=words, committed_until=1.0, limit=3.5, cap=4.0) \
            == pytest.approx(1.1)

    def test_nothing_committed_is_capped_at_overlap_cap(self):
        assert self.nws(limit=0.5, cap=1.0) == pytest.approx(3.0)

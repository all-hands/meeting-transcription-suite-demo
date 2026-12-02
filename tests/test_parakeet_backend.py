from __future__ import annotations

import numpy as np

import engine_bridge

engine_bridge.ensure_path()

import asr_backends as ab  # noqa: E402  (engine dir on sys.path)

SR = 16000


def test_cuts_cover_every_sample_and_land_in_the_pause():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.1, SR * 70).astype(np.float32)
    audio[int(SR * 24.0):int(SR * 24.4)] = 0.0
    cuts = ab.quiet_cut_points(audio, SR)
    assert cuts[0] == 0 and cuts[-1] == len(audio)
    lengths = np.diff(cuts) / SR
    assert all(lengths[:-1] >= ab.PARAKEET_MIN_CHUNK_S)
    assert all(lengths <= ab.PARAKEET_MAX_CHUNK_S)
    assert 24.0 <= cuts[1] / SR <= 24.4


def test_short_audio_is_one_piece():
    assert ab.quiet_cut_points(np.zeros(SR * 10, np.float32), SR) == [0, SR * 10]


def test_tokens_join_into_raw_words_with_their_offset():
    tokens = [{"token": "Hel", "start": 0.0, "end": 0.2},
              {"token": "lo", "start": 0.2, "end": 0.3},
              {"token": " world", "start": 0.4, "end": 0.7},
              {"token": ".", "start": 0.7, "end": 0.7}]
    assert ab._tokens_to_words(tokens, 10.0) == [
        (10.0, 10.3, " Hello"), (10.4, 10.7, " world.")]


def test_words_split_at_pauses_and_keep_their_words():
    words = [(0.0, 0.4, " yes"), (0.5, 0.9, " right"),
             (2.0, 2.3, " so"), (2.4, 2.8, " anyway")]
    segs = ab.words_to_segments(words)
    assert [s.text for s in segs] == ["yes right", "so anyway"]
    assert segs[1].start == 2.0 and segs[1].words == words[2:]


def test_long_speech_splits_at_a_sentence_end_or_the_cap():
    words = [(i * 0.5, i * 0.5 + 0.4, " word.") for i in range(100)]
    segs = ab.words_to_segments(words)
    assert len(segs) > 1
    assert all(s.end - s.start <= ab.PARAKEET_SEGMENT_MAX_S + 0.5 for s in segs)
    assert sum(len(s.words) for s in segs) == 100

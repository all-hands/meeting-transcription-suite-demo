import pytest

from run_log import VisibleLog, estimate_from_log

OK = ('{"event":"estimate","total_seconds":4.3,"asr_seconds":4.3,'
      '"diarization_seconds":0.0,"audio_minutes":0.5}')
TEXT = "[estimate] Estimated total: 7 s (0.1 min)"


def test_well_formed_json_estimate():
    assert estimate_from_log(OK + "\n") == (
        "Estimated total: 4 s (0.1 min) for 0.5 min of audio (ASR ~4 s, diarization ~0 s)")


def test_sparse_event_renders_its_total():
    assert estimate_from_log('{"event":"estimate","total_seconds":120}') == (
        "Estimated total: 120 s (2.0 min)")


def test_text_marker_still_works_without_json():
    assert estimate_from_log("noise\n  " + TEXT + "\n") == "Estimated total: 7 s (0.1 min)"


def test_other_events_and_noise_are_ignored():
    log = '{"event":"probe_start"}\ngarbage\n{not json\n' + OK + "\n"
    assert estimate_from_log(log).startswith("Estimated total: 4 s")


@pytest.mark.parametrize("bad", [
    '{"event":"estimate","total_seconds":5,"audio_minutes":"x"}',
    '{"event":"estimate","total_seconds":5,"asr_seconds":null}',
    '{"event":"estimate","total_seconds":5,"diarization_seconds":[1]}',
    '{"event":"estimate","total_seconds":5,"asr_seconds":true}',
    '{"event":"estimate","total_seconds":true}',
    '{"event":"estimate","total_seconds":false}',
    '{"event":"estimate","total_seconds":"12"}',
    '{"event":"estimate","total_seconds":null}',
    '{"event":"estimate"}',
    '{"event":"estimate","total_seconds":Infinity}',
    '{"event":"estimate","total_seconds":-Infinity}',
    '{"event":"estimate","total_seconds":NaN}',
    '{"event":"estimate","total_seconds":5,"asr_seconds":NaN}',
    '{"event":"estimate","total_seconds":1' + "0" * 400 + "}",
    '{"event":"estimate","total_seconds":{"a":1}}',
    '{"event":["estimate"],"total_seconds":5}',
])
def test_malformed_estimate_falls_through_to_no_estimate(bad):
    assert estimate_from_log(bad + "\n") is None


@pytest.mark.parametrize("bad", [
    '{"event":"estimate","total_seconds":5,"audio_minutes":"x"}',
    '{"event":"estimate","total_seconds":true}',
    '{"event":"estimate","total_seconds":NaN}',
])
def test_malformed_estimate_falls_through_to_the_text_line(bad):
    assert estimate_from_log(bad + "\n" + TEXT + "\n") == "Estimated total: 7 s (0.1 min)"


def test_a_malformed_event_does_not_hide_a_later_good_one():
    bad = '{"event":"estimate","total_seconds":true}'
    assert estimate_from_log(bad + "\n" + OK + "\n").startswith("Estimated total: 4 s")


@pytest.mark.parametrize("opener", ["[", '{"event":"estimate","total_seconds":'
                                    + "[" * 100_000, '{"a":' * 100_000])
def test_pathological_nesting_does_not_raise(opener):
    assert estimate_from_log(opener + "\n" + TEXT + "\n") == "Estimated total: 7 s (0.1 min)"
    assert estimate_from_log(opener + "\n") is None


def test_empty_and_blank_logs():
    assert estimate_from_log("") is None
    assert estimate_from_log("\n\n  \n") is None


def test_visible_log_hides_json_events_but_keeps_them_for_the_parser():
    lines = ['{"event":"probe_start"}\n', "loading model\n", OK + "\n",
             "[estimate] Estimated total: 4 s\n", '{"not":"an event"}\n',
             "{broken json\n", "\n✅  Done — exit code 0.\n"]
    log = VisibleLog(iter(lines))
    shown = list(log)
    assert shown == ["loading model\n", "[estimate] Estimated total: 4 s\n",
                     '{"not":"an event"}\n', "{broken json\n",
                     "\n✅  Done — exit code 0.\n"]
    assert log.text == "".join(lines)
    assert estimate_from_log(log.text).startswith("Estimated total: 4 s")

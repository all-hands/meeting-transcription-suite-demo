import format_converter as fc
from format_converter import Segment

SEGS = [
    Segment(0.0, 2.5, "Hello everyone", "Alice"),
    Segment(2.5, 6.0, "Second line", "Bob"),
]


def _valid_run_json(tmp_path):
    run = tmp_path / "run.json"
    run.write_text(fc.write_json(SEGS), encoding="utf-8")
    return run


def _collect():
    errors = []
    return errors, lambda fmt, exc: errors.append((fmt, type(exc).__name__))


def test_truncated_json_is_kept_when_txt_conversion_fails(tmp_path):
    run = tmp_path / "run.json"
    run.write_text('{"segments": [{"start": 0.0, "end": 3.', encoding="utf-8")
    errors, on_error = _collect()

    created = fc.fan_out(run, tmp_path / "run", [".txt"], on_error=on_error)

    assert created == []
    assert errors == [(".txt", "JSONDecodeError")]
    assert run.exists(), "the only transcript artifact must survive a failed conversion"


def test_json_is_kept_when_output_path_is_obstructed(tmp_path):
    run = _valid_run_json(tmp_path)
    (tmp_path / "run.txt").mkdir()
    errors, on_error = _collect()

    created = fc.fan_out(run, tmp_path / "run", [".txt"], on_error=on_error)

    assert created == []
    assert [fmt for fmt, _ in errors] == [".txt"]
    assert run.exists(), "the JSON must survive when the .txt output cannot be written"


def test_json_is_kept_when_no_formats_are_given(tmp_path):
    run = _valid_run_json(tmp_path)

    created = fc.fan_out(run, tmp_path / "run", [])

    assert created == []
    assert run.exists()


def test_json_is_kept_when_one_of_several_conversions_fails(tmp_path):
    run = _valid_run_json(tmp_path)
    (tmp_path / "run.srt").mkdir()
    errors, on_error = _collect()

    created = fc.fan_out(run, tmp_path / "run", [".txt", ".srt"], on_error=on_error)

    assert created == [tmp_path / "run.txt"]
    assert [fmt for fmt, _ in errors] == [".srt"]
    assert run.exists()


def test_json_is_removed_after_every_conversion_succeeds(tmp_path):
    run = _valid_run_json(tmp_path)

    created = fc.fan_out(run, tmp_path / "run", [".txt"])

    assert created == [tmp_path / "run.txt"]
    assert (tmp_path / "run.txt").exists()
    assert not run.exists()


def test_json_is_kept_when_json_is_requested(tmp_path):
    run = _valid_run_json(tmp_path)

    created = fc.fan_out(run, tmp_path / "run", [".json", ".txt"])

    assert run in created
    assert run.exists()

import sys

import processing as P


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_failed_child_with_stale_output_is_not_accepted(tmp_path):
    stale = tmp_path / "run.json"
    stale.write_text('{"segments": []}', encoding="utf-8")
    status: dict = {}

    lines = list(P.run_cli(
        _py("import sys; print('ValueError: unknown model id'); sys.exit(3)"),
        status=status))

    assert status.get("returncode") == 3
    assert any("Process exited with code 3" in line for line in lines)
    assert stale.exists()
    assert P.run_accepted(status, stale) is False


def test_successful_child_that_wrote_output_is_accepted(tmp_path):
    out = tmp_path / "run.json"
    status: dict = {}

    list(P.run_cli(_py(f"open({str(out)!r}, 'w').write('{{}}')"), status=status))

    assert status.get("returncode") == 0
    assert P.run_accepted(status, out) is True


def test_successful_child_without_output_is_not_accepted(tmp_path):
    out = tmp_path / "run.json"
    status: dict = {}

    list(P.run_cli(_py("pass"), status=status))

    assert status.get("returncode") == 0
    assert P.run_accepted(status, out) is False


def test_missing_command_is_not_accepted_even_with_stale_output(tmp_path):
    stale = tmp_path / "run.json"
    stale.write_text("{}", encoding="utf-8")
    status: dict = {}

    lines = list(P.run_cli([str(tmp_path / "no-such-binary")], status=status))

    assert any("Command not found" in line for line in lines)
    assert "returncode" not in status
    assert P.run_accepted(status, stale) is False


def test_no_status_means_not_accepted(tmp_path):
    out = tmp_path / "run.json"
    out.write_text("{}", encoding="utf-8")

    assert P.run_accepted({}, out) is False


def test_verdict_lines_are_unchanged_without_status_argument():
    lines = list(P.run_cli(_py("print('hi')")))

    assert lines[0] == "hi\n"
    assert lines[-1] == "\n✅  Done — exit code 0.\n"

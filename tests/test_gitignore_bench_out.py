from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

ARTIFACTS = [
    "bench_out/parakeet-tdt-0.6b-v3.txt",
    "bench_out/benchmark.md",
    "bench_out/benchmark.csv",
    "bench_out/parakeet-tdt-0.6b-v3.log",
    "engine/bench_out/parakeet-tdt-0.6b-v3.txt",
    "engine/bench_out/benchmark.md",
]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
@pytest.mark.parametrize("path", ARTIFACTS)
def test_benchmark_artifacts_are_git_ignored(path):
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path],
        cwd=REPO, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"{path} is not ignored: {result.stderr.strip()}"

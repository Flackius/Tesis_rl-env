"""End-to-end check of scripts/watch.py, run as a user would run it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "watch.py"


def run_watch(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=240,
    )


def test_records_one_episode_to_a_gif(tmp_path):
    gif = tmp_path / "patrol.gif"
    result = run_watch(
        "--policy", "aim_random_walk", "--map", "city", "--n-drones", "3",
        "--ticks", "20", "--speed", "10", "--dpi", "40", "--save", str(gif),
    )

    assert result.returncode == 0, result.stderr
    assert "episode 1:" in result.stdout
    with Image.open(gif) as image:
        assert image.n_frames == 3  # ticks 0, 10 and 20


def test_ppo_without_a_model_is_a_usage_error():
    result = run_watch("--policy", "ppo")
    assert result.returncode == 2
    assert "--model" in result.stderr


def test_only_gif_output_is_supported(tmp_path):
    result = run_watch("--save", str(tmp_path / "patrol.mp4"))
    assert result.returncode == 2
    assert ".gif" in result.stderr

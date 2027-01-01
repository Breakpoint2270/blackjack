"""The pictures for the README."""

import os
import subprocess
import sys

import pytest
from PySide6.QtGui import QImage

from blackjack_coach.ui import preview
from blackjack_coach.ui.samples import panel_samples, report_samples, review_samples


def colours(image: QImage) -> int:
    small = image.scaled(60, 60)
    return len({small.pixel(x, y) for x in range(60) for y in range(60)})


@pytest.fixture(scope="module")
def pictures(themed, tmp_path_factory):
    out = tmp_path_factory.mktemp("preview") / "made by the command"
    assert preview.main(["--out", str(out)]) == 0
    return {file.stem: QImage(str(file)) for file in out.glob("*.png")}


def test_there_is_one_for_every_state(pictures):
    assert {f"panel-{name}" for name in panel_samples()} <= set(pictures)
    assert {f"report-{name}" for name in report_samples()} <= set(pictures)
    assert {f"review-{name}" for name in review_samples()} <= set(pictures)
    for name in ("panel-add-a-card", "panel-last-round", "panel-add-to-last-round", "report-all-sessions",
                 "report-read", "report-table", "report-table-of-sessions", "review-this-session",
                 "review-ask", "review-wrong", "review-misread", "review-right", "review-ask-insurance",
                 "review-insurance", "review-score"):  # fmt: skip
        assert name in pictures
    for name in ("panel-correct-a-card", "pad-split", "pad-surrender", "selector-1-table", "selector-2-dealer",
                 "selector-3-my-cards", "selector-other-monitor", "settings-table-rules", "settings-refused"):  # fmt: skip
        assert name in pictures


def test_each_shows_something_and_no_two_are_the_same(pictures):
    assert all(colours(image) > 8 for image in pictures.values())
    different = {(image.width(), image.height(), bytes(image.constBits())) for image in pictures.values()}
    assert len(different) == len(pictures)


def test_runs_as_a_command_without_a_screen(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    command = [sys.executable, "-m", "blackjack_coach.ui.preview", "--out", str(tmp_path / "new")]
    done = subprocess.run(
        command, env=env | {"QT_SCALE_FACTOR": "2"}, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    files = done.stdout.splitlines()
    assert files and all(QImage(file).width() > 0 for file in files)
    assert QImage(str(tmp_path / "new" / "panel-stand.png")).width() == 600

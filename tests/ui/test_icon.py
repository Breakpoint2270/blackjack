"""The app's picture: in its windows, on the desktop and in the menus."""

import struct
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage

import blackjack_coach.ui
from blackjack_coach.ui import apply_theme, icon

HERE = Path(blackjack_coach.ui.__file__).parent


def pictures(file: Path) -> dict[int, QImage]:
    """What is in an .ico file, by its size."""
    data = file.read_bytes()
    _, kind, count = struct.unpack_from("<HHH", data)
    assert kind == 1
    found = {}
    for n in range(count):
        width, height, _, _, planes, bits, length, start = struct.unpack_from("<BBBBHHII", data, 6 + 16 * n)
        picture = QImage.fromData(data[start : start + length])
        assert (width or 256, height or 256) == (picture.width(), picture.height()) and (planes, bits) == (
            1,
            32,
        )
        found[picture.width()] = picture
    return found


def as_numbers(picture: QImage) -> np.ndarray:
    picture = picture.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.array(picture.constBits(), np.uint8).reshape(picture.height(), picture.width(), 4).astype(int)


def test_the_windows_of_the_app_show_it(qapp):
    apply_theme(qapp)
    assert {size.width() for size in qapp.windowIcon().availableSizes()} >= {16, 32, 48, 256}


def test_windows_finds_every_size_that_it_shows(qapp):
    """At 100, 125, 150 and 200 %: in the title bar, in the task bar and on the desktop."""
    assert {*pictures(HERE / "icon.ico")} >= {16, 20, 24, 32, 40, 48, 64, 72, 96, 256}


@pytest.mark.parametrize("size", icon.SIZES)
def test_the_files_show_what_the_app_draws(qapp, size):
    """If not, write them again: python -m blackjack_coach.ui.icon"""
    drawn = as_numbers(icon.draw(size))
    assert np.abs(as_numbers(pictures(HERE / "icon.ico")[size]) - drawn).mean() < 2
    if size == 256:
        assert np.abs(as_numbers(QImage(str(HERE / "icon.png"))) - drawn).mean() < 2


@pytest.mark.parametrize("size", icon.SIZES)
def test_it_can_be_seen_on_any_ground(qapp, size):
    """A card of paper on the dark of the panel. Around it there is nothing."""
    drawn = as_numbers(icon.draw(size))
    assert drawn[0, 0, 3] < 40, "the corners are round"
    light = (drawn[..., :3].min(axis=2) > 190) & (drawn[..., 3] > 250)
    dark = (drawn[..., :3].max(axis=2) < 70) & (drawn[..., 3] > 250)
    assert light.mean() > 0.15 and dark.mean() > 0.3

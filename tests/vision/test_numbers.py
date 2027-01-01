"""Numbers that a table prints, such as the total beside a hand."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter

from blackjack_coach.vision.mock.looks import families
from blackjack_coach.vision.mock.qt import ensure_qt
from blackjack_coach.vision.numbers import read_numbers

#: How sure the reader has to be for anybody to believe it.
SURE = 0.9
GREEN, BLACK, WHITE = (22, 92, 56), (10, 10, 12), (255, 255, 255)


def lettering(
    text: str,
    size: float = 15,
    family: str = "DejaVu Sans",
    *,
    ink=WHITE,
    ground=BLACK,
    bold: bool = True,
    spacing: float = 0.0,
    label: str = "",
) -> tuple[np.ndarray, QRectF]:
    """A badge with this text on green cloth, with a label at its left if wanted; and where the badge is."""
    ensure_qt()
    font = QFont(family)
    font.setPixelSize(round(size))
    font.setBold(bold)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    wide, high = QFontMetricsF(font).horizontalAdvance(text), QFontMetricsF(font).height()
    thin = QFont(family)
    thin.setPixelSize(round(0.8 * size))
    thin.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.3 * size)
    left = 2 * size + (QFontMetricsF(thin).horizontalAdvance(label) + size if label else 0)
    box = QRectF(left, 2 * size, wide + 1.2 * size, 1.5 * high)
    image = QImage(round(box.right() + 2 * size), round(box.bottom() + 2 * size), QImage.Format.Format_RGB32)
    image.fill(QColor(*GREEN))
    p = QPainter(image)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    if label:
        p.setPen(QColor(150, 190, 165))
        p.setFont(thin)
        p.drawText(QPointF(2 * size, box.center().y() + 0.3 * size), label)
    p.setPen(QColor(90, 120, 100))
    p.setBrush(QColor(*ground))
    p.drawRoundedRect(box, 0.25 * size, 0.25 * size)
    p.setPen(QColor(*ink))
    p.setFont(font)
    p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)
    return pixels[:, : image.width(), :3].copy(), box


def read(picture: np.ndarray) -> list[str]:
    return [number.text for number in read_numbers(picture) if number.confidence >= SURE]


TOTALS = (
    "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "26",
    "1/11", "2/12", "3/13", "4/14", "5/15", "6/16", "7/17", "8/18", "9/19", "10/20", "2+", "3+", "10+", "11+",
)  # fmt: skip


@pytest.mark.parametrize("text", TOTALS)
def test_a_total_on_a_badge_is_read(text):
    picture, _ = lettering(text)
    assert read(picture) == [text]


@pytest.mark.parametrize("family", families())
def test_every_font_of_the_practice_tables(family):
    wrong = [text for text in TOTALS[::3] if read(lettering(text, 17, family)[0]) != [text]]
    assert not wrong


@pytest.mark.parametrize("family", families(held_out=True))
def test_fonts_that_the_reader_has_never_seen(family):
    wrong = [text for text in TOTALS[1::3] if read(lettering(text, 17, family)[0]) != [text]]
    assert not wrong


@pytest.mark.parametrize("size", (13, 17, 24))
def test_a_3_may_have_a_flat_top(size):
    """As in Montserrat or JetBrains Mono. The letter "ezh" looks the same in every font."""
    wrong = [
        text
        for text in ("3", "13", "23", "3/13", "3+")
        if read(lettering(text.replace("3", "\u01b7"), size)[0]) != [text]
    ]
    assert not wrong


@pytest.mark.parametrize("size", (13, 17, 24))
def test_a_1_may_be_a_stroke_with_a_short_flag(size):
    """As in Montserrat, Century Gothic or URW Gothic. In Inter a tone letter looks the same."""
    wrong = [
        text
        for text in ("1", "10", "16", "17", "21", "1+", "7/17")
        if read(lettering(text.replace("1", "\u02e5"), size, "Inter")[0]) != [text]
    ]
    assert not wrong


@pytest.mark.parametrize("size", (11, 13, 18, 24, 36, 60))
def test_small_and_large_numbers(size):
    wrong = [text for text in ("7", "16", "20", "3/13", "8/18") if read(lettering(text, size)[0]) != [text]]
    assert not wrong


@pytest.mark.parametrize(
    "ink, ground",
    [(BLACK, WHITE), (WHITE, GREEN), ((255, 220, 90), (60, 20, 20)), ((200, 30, 30), (245, 240, 225))],
    ids=["dark on light", "on the cloth", "yellow on brown", "red on cream"],
)
def test_ink_and_ground_of_any_colour(ink, ground):
    wrong = [
        t for t in ("5", "13", "19", "4/14", "10+") if read(lettering(t, ink=ink, ground=ground)[0]) != [t]
    ]
    assert not wrong


@pytest.mark.parametrize("spacing", (-1.5, -1.0, 2.0, 4.0))
def test_digits_that_touch_or_stand_apart(spacing):
    wrong = [
        t
        for t in ("12", "16", "18", "20", "7/17", "10/20")
        if read(lettering(t, 20, spacing=spacing)[0]) != [t]
    ]
    assert not wrong


@pytest.mark.parametrize("label", ("YOU", "DEALER", "Hand 2:"))
def test_the_label_beside_the_badge_is_no_part_of_the_number(label):
    assert "17" in read(lettering("17", label=label)[0])
    assert "10/20" in read(lettering("10/20", label=label)[0])


@pytest.mark.parametrize(
    "text", ("BJ", "BUST", "YOU", "DEALER", "Blackjack", "Bet", "WIN", "Stand", "IOU", "SOS", "?")
)
def test_a_word_is_no_number(text):
    assert read(lettering(text, 18)[0]) == []


@pytest.mark.parametrize("text", ("-3", "+5", "-11", "1.5", "-0.5", "6.0"))
def test_counts_have_signs_and_points(text):
    assert read(lettering(text, 17)[0]) == [text]


def test_a_number_is_where_it_says():
    picture, badge = lettering("7/17", 20)
    (number,) = read_numbers(picture)
    assert badge.left() < number.box.x and number.box.right < badge.right()
    assert badge.top() < number.box.y and number.box.bottom < badge.bottom()
    assert abs(number.box.center[0] - badge.center().x()) <= 2


def test_pictures_without_any_number():
    assert read_numbers(np.zeros((0, 0, 3), np.uint8)) == []
    assert read_numbers(np.full((40, 200, 3), 90, np.uint8)) == []
    noise = np.random.default_rng(1).integers(0, 256, (80, 200, 3), np.uint8)
    assert read(noise) == []

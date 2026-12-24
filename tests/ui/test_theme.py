"""Colours that can be read by everybody, and the typeface that came with the app."""

from itertools import combinations

import pytest
from PySide6.QtGui import QColor, QFontInfo, QFontMetricsF

from blackjack_coach.interfaces import Action
from blackjack_coach.ui import theme

from .inspection import contrast

ON_DARK = [(ink, ground) for ink in (theme.CHALK, theme.DUST) for ground in (theme.RAIL, theme.CUSHION)]
ON_PAPER = [
    (ink, ground) for ink in (theme.INK, theme.INK_SOFT) for ground in (theme.PAPER, theme.PAPER_SHADE)
]
ON_KEYS = [(theme.CHALK, theme.CUSHION_LIT), (theme.PAPER, theme.INK), (theme.PAPER_SHADE, theme.INK)]
ON_MOVES = [(theme.INK, colour) for colour in theme.MOVE_COLORS.values()]
MOVES_AS_INK = [(colour, theme.RAIL) for colour in theme.MOVE_COLORS.values()]


@pytest.mark.parametrize(("ink", "ground"), ON_DARK + ON_PAPER + ON_KEYS + ON_MOVES + MOVES_AS_INK)
def test_text_stands_out(ink, ground):
    assert contrast(QColor(ink), QColor(ground)) >= 4.5


def test_every_move_has_its_own_colour():
    assert set(theme.MOVE_COLORS) == set(Action) - {Action.INSURANCE}
    for one, two in combinations(theme.MOVE_COLORS.values(), 2):
        a, b = QColor(one), QColor(two)
        assert max(abs(a.red() - b.red()), abs(a.green() - b.green()), abs(a.blue() - b.blue())) >= 30


@pytest.mark.parametrize("weight", [theme.REGULAR, theme.MEDIUM, theme.STRONG])
def test_the_bundled_typeface_is_used(weight):
    info = QFontInfo(theme.font(14, weight))
    assert info.family().startswith(theme.FAMILY)
    assert info.pixelSize() == 14


def test_figures_have_equal_width():
    """Numbers change all the time and must not wobble."""
    metrics = QFontMetricsF(theme.font(19, theme.STRONG))
    assert len({metrics.horizontalAdvance(digit) for digit in "0123456789"}) == 1


def test_the_licence_of_the_typeface_comes_along():
    assert "SIL OPEN FONT LICENSE" in (theme.FONT_DIR / "OFL.txt").read_text(encoding="utf-8")

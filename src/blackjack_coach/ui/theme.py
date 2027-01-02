"""Colours, type and the app-wide look.

The panel borrows from two things on a real blackjack table. The dark ground is the padded rail you lean
on. The colours come from the printed strategy card, where every move has its own ink. That gives two rules
that hold everywhere in the interface:

* **A colour always means a move.** Hit is green on the panel, on the pad and in the list of options, and
  nothing else is green. Good and bad are told apart by a sign and a word, never by colour.
* **Paper means it needs you.** Cards you can correct, questions, warnings and the bet to place are the
  only things printed on light card stock.

One typeface, bundled so that the narrow panel looks and fits the same on every system: Barlow Semi
Condensed (SIL Open Font License, see ``fonts/OFL.txt``), with figures of equal width.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QToolTip

from ..interfaces import Action

RAIL = "#231F1D"  # the ground of the panel and the pad
CUSHION = "#332D2A"  # raised areas and keys
CUSHION_LIT = "#453D38"  # a key under the pointer
SEAM = "#574E48"  # hairlines; decoration only
PAPER = "#F3ECDE"  # card stock
PAPER_SHADE = "#DDD3C2"  # a paper key under the pointer
INK = RAIL  # text on paper and on the move colours
INK_SOFT = "#5F544C"  # secondary text on paper
CHALK = PAPER  # text on the rail
DUST = "#B9AEA3"  # secondary text on the rail

MOVE_COLORS: dict[Action, str] = {
    Action.HIT: "#7CC5A1",
    Action.STAND: "#E98C74",
    Action.DOUBLE: "#E6C262",
    Action.SPLIT: "#93B4EE",
    Action.SURRENDER: "#C9BFC7",
}

#: The style of a scroll bar, for the style sheet of a window that scrolls.
SCROLL_BAR = f"""
QScrollBar:vertical {{ background: {RAIL}; width: 10px; margin: 0; border: none; }}
QScrollBar::handle:vertical {{ background: {SEAM}; border-radius: 4px; min-height: 30px; margin: 1px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
"""

FAMILY = "Barlow Semi Condensed"
#: Only for the case that the bundled files cannot be loaded: other narrow faces.
FALLBACKS = ["Bahnschrift SemiCondensed", "Arial Narrow", "DejaVu Sans Condensed"]
FONT_DIR = Path(__file__).parent / "fonts"

REGULAR = QFont.Weight.Normal
MEDIUM = QFont.Weight.Medium
STRONG = QFont.Weight.DemiBold


@lru_cache(maxsize=1)
def _load_fonts() -> None:
    for file in sorted(FONT_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(file))


@lru_cache(maxsize=64)
def font(size: int, weight: QFont.Weight = REGULAR) -> QFont:
    """The interface typeface at ``size`` pixels. Treat the result as read-only: it is shared."""
    _load_fonts()
    made = QFont([FAMILY, *FALLBACKS])
    made.setPixelSize(size)
    made.setWeight(weight)
    made.setFeature(QFont.Tag("tnum"), 1)
    return made


@lru_cache(maxsize=64)
def color(name: str) -> QColor:
    return QColor(name)


def apply_theme(app: QApplication) -> None:
    """Dark look for everything the widgets do not paint themselves: dialogs, menus, tooltips."""
    from .icon import app_icon  # it needs the colours from here

    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # Qt 6.8; makes the title bars of dialogs dark as well
        hints.setColorScheme(Qt.ColorScheme.Dark)
    role = QPalette.ColorRole
    palette = QPalette(color(RAIL))
    for which, name in {
        role.Window: RAIL,
        role.WindowText: CHALK,
        role.Base: CUSHION,
        role.AlternateBase: RAIL,
        role.Text: CHALK,
        role.Button: CUSHION,
        role.ButtonText: CHALK,
        role.BrightText: PAPER,
        role.PlaceholderText: DUST,
        role.Highlight: PAPER,
        role.HighlightedText: INK,
        role.Accent: PAPER,
        role.Link: PAPER,
        role.ToolTipBase: PAPER,
        role.ToolTipText: INK,
    }.items():
        palette.setColor(which, color(name))
    for which in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, which, color(SEAM).lighter(150))
    app.setPalette(palette)
    app.setFont(font(13))
    QToolTip.setPalette(palette)
    QToolTip.setFont(font(13))

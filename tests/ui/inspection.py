"""Looks at a rendered window the way a critical user would: what does it say, does everything fit, is it
readable, can the keyboard reach it?"""

from itertools import combinations

from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF
from PySide6.QtWidgets import QAbstractButton, QWidget

from blackjack_coach.ui.parts import CardChip, Key, Text
from blackjack_coach.ui.sections import MoveTag


def visible(window: QWidget, kind) -> list:
    return [w for w in window.findChildren(kind) if w.isVisibleTo(window)]


def texts(window: QWidget) -> list[str]:
    """Everything the labels say, in full, even if it is shortened on screen."""
    return [t.text() for t in visible(window, Text) if t.text()]


def key(window: QWidget, name: str) -> QAbstractButton:
    """The one visible button with this accessible name."""
    found = [b for b in visible(window, QAbstractButton) if b.accessibleName() == name]
    assert len(found) == 1, (
        f"{len(found)} buttons called {name!r} among {[b.accessibleName() for b in visible(window, QAbstractButton)]}"
    )
    return found[0]


def ink_boxes(label: Text, window: QWidget) -> list[QRectF]:
    """Where the characters of ``label`` are, line by line, in window coordinates."""
    metrics, origin = QFontMetricsF(label.font()), label.mapTo(window, QPoint(0, 0))
    boxes = []
    for n, line in enumerate(label.lines()):
        if not line:
            continue
        wide = metrics.horizontalAdvance(line)
        align = label.alignment()
        x = 0.0
        if align & Qt.AlignmentFlag.AlignRight:
            x = label.width() - wide
        elif align & Qt.AlignmentFlag.AlignHCenter:
            x = (label.width() - wide) / 2
        ink = metrics.tightBoundingRect(line)
        baseline = n * label.fontMetrics().lineSpacing() + metrics.ascent()
        boxes.append(QRectF(origin.x() + x, origin.y() + baseline + ink.top(), wide, ink.height()))
    return boxes


def overflow(window: QWidget, *, may_be_cut: tuple[Text, ...] = ()) -> list[str]:
    """Everything that is cut off, runs into something else or lies outside the window."""
    found = []
    inside = QRectF(window.rect())
    labels = [t for t in visible(window, Text) if t.text()]
    placed = [(f"text {t.text()!r}", box) for t in labels for box in ink_boxes(t, window)]
    for t in labels:
        if t.is_cut() and t not in may_be_cut:
            found.append(f"text {t.text()!r} is shortened to {t.lines()}")
    buttons = [b for b in visible(window, QAbstractButton)]
    rects = {b: QRect(b.mapTo(window, QPoint(0, 0)), b.size()) for b in buttons}
    for b in buttons:
        if isinstance(b, (Key, MoveTag)) and b.label_width() > b.width() - 4:
            found.append(f"key {b.text()!r} needs {b.label_width():.0f} px and has {b.width()}")
        parent = b.parentWidget()
        if not parent.rect().contains(b.geometry()):
            found.append(f"button {b.accessibleName()!r} sticks out of its strip")
    placed += [(f"button {b.accessibleName()!r}", QRectF(r)) for b, r in rects.items()]
    for name, box in placed:
        if not inside.contains(box):
            found.append(f"{name} is outside the window")
    for (one, a), (two, b) in combinations(placed, 2):
        chips = one.startswith("button") and two.startswith("button")
        if a.intersects(b) and not (chips and _are_chips(buttons, one, two)):
            found.append(f"{one} runs into {two}")
    return found


def _are_chips(buttons, one: str, two: str) -> bool:
    """Cards of a long hand lie over each other on purpose."""
    names = {f"button {b.accessibleName()!r}" for b in buttons if isinstance(b, CardChip)}
    return one in names and two in names


def contrast(one: QColor, two: QColor) -> float:
    """WCAG contrast ratio."""

    def luminance(c: QColor) -> float:
        parts = [
            v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
            for v in (c.redF(), c.greenF(), c.blueF())
        ]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    light, dark = sorted((luminance(one), luminance(two)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def hard_to_read(window: QWidget, least: float = 4.5) -> list[str]:
    """Labels whose ink has too little contrast with what is really painted behind them."""
    image = window.grab().toImage()
    scale = image.devicePixelRatio()
    found = []
    for label in visible(window, Text):
        for box in ink_boxes(label, window) if label.text() else ():
            # Just left of the first character there is nothing but background.
            x, y = max(0.0, box.left() - 1.5), box.center().y()
            behind = image.pixelColor(int(x * scale), int(y * scale))
            ratio = contrast(QColor(label.ink), behind)
            if ratio < least:
                found.append(f"{label.text()!r}: {ratio:.1f} ({label.ink} on {behind.name()})")
    for tag in visible(window, MoveTag):
        corner = tag.mapTo(window, QPoint(4, tag.height() // 2))
        behind = image.pixelColor(int(corner.x() * scale), int(corner.y() * scale))
        ratio = contrast(QColor(tag.ink), behind)
        if ratio < least:
            found.append(f"{tag.accessibleName()!r}: {ratio:.1f} ({tag.ink} on {behind.name()})")
    return found


def unnamed(window: QWidget) -> list[QAbstractButton]:
    return [b for b in visible(window, QAbstractButton) if not b.accessibleName().strip()]

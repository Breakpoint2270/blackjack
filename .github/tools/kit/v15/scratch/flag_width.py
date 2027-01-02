from blackjack_coach.vision.mock.qt import ensure_qt
ensure_qt()
from PySide6.QtCore import QPointF
from PySide6.QtGui import QFont, QPainterPath
from blackjack_coach.vision.mock.looks import families
from blackjack_coach.vision.train_words import FANCY
def ratio(f, c, bold, italic=False):
    font = QFont(f); font.setPixelSize(100); font.setBold(bold); font.setItalic(italic)
    p = QPainterPath(); p.addText(QPointF(0, 0), font, c); b = p.boundingRect()
    return round(b.width() / b.height(), 2)
for f in ("URW Gothic", *families(), *FANCY):
    print(f"{f:24}", "1:", ratio(f, "1", False), ratio(f, "1", True), " flag:", ratio(f, "\u02e5", False), ratio(f, "\u02e5", True), " italic:", ratio(f, "\u02e5", False, True), ratio(f, "\u02e5", True, True))

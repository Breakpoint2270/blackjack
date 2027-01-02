import sys
from blackjack_coach.vision.mock.qt import ensure_qt
ensure_qt()
from PySide6.QtGui import QFont, QRawFont, QFontMetricsF
from blackjack_coach.vision.mock.looks import families
from blackjack_coach.vision.train_words import FANCY
for f in (*families(), *FANCY, *families(held_out=True)):
    font = QFont(f); font.setPixelSize(40); font.setBold(True)
    raw = QRawFont.fromFont(font)
    print(f, raw.familyName(), [c for c in "\u02e5\u01b7" if raw.supportsCharacter(ord(c))], round(QFontMetricsF(font).horizontalAdvance("\u02e5"),1), round(QFontMetricsF(font).horizontalAdvance("1"),1))

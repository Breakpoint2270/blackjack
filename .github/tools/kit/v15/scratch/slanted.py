import random
from blackjack_coach.vision.mock.qt import ensure_qt
ensure_qt()
from PySide6.QtCore import QPointF
from PySide6.QtGui import QFont, QPainterPath, QFontInfo, QPainterPathStroker
from blackjack_coach.vision.mock.looks import families
from blackjack_coach.vision.train_words import FANCY
def right_edge(path, y):
    b = path.boundingRect()
    xs = [x / 4 for x in range(int(4 * b.left()) - 4, int(4 * b.right()) + 4) if path.contains(QPointF(x / 4, y))]
    return max(xs, default=None)
for f in dict.fromkeys((*families(), *FANCY)):
    for w in (QFont.Weight.Normal, QFont.Weight.Bold, QFont.Weight.Black):
        font = QFont(f); font.setPixelSize(100); font.setWeight(w)
        p = QPainterPath(); p.addText(QPointF(0, 0), font, "\u02e5"); b = p.boundingRect()
        top, low = right_edge(p, b.top() + 0.1 * b.height()), right_edge(p, b.bottom() - 0.1 * b.height())
        if top is not None and low is not None and abs(top - low) > 4:
            print(f, w, QFontInfo(font).italic(), QFontInfo(font).style(), round(top - low, 1))

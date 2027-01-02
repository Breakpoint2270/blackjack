import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontMetricsF
app = QApplication(sys.argv[:1])
from blackjack_coach.ui.parts import Text
from blackjack_coach.ui import theme
for words in sys.argv[2:]:
    t = Text(None, int(sys.argv[1]), ink=theme.INK); print(f"{QFontMetricsF(t.font()).horizontalAdvance(words):.1f} {words}")

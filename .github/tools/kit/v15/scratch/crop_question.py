import sys
from PySide6.QtWidgets import QApplication
app = QApplication([])
from blackjack_coach.ui.theme import apply_theme
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples
apply_theme(app)
panel = SidePanel()
panel.render(panel_samples()["total-question"])
ratio = panel.grab().devicePixelRatio()
card = panel.question.geometry()
print(card, ratio)
image = panel.grab().toImage()
piece = image.copy(0, round(card.y() * ratio), image.width(), round(card.height() * ratio))
print(piece.width(), piece.height(), piece.save(sys.argv[1]))

"""How the question looks, next to the panel."""
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from blackjack_coach.app import coach
from blackjack_coach.ui import apply_theme, SidePanel
app = QApplication([])
apply_theme(app)
panel = SidePanel(); panel.show()
def look():
    box = QApplication.activeModalWidget()
    box.grab().save(sys.argv[1]); print(box.size()); box.reject()
QTimer.singleShot(300, look)
coach.ask_text(panel, coach._WHAT_WAS_WRONG.format("on your desktop"))

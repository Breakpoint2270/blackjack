import sys
from dataclasses import replace
from PySide6.QtWidgets import QApplication
from blackjack_coach.interfaces import Level
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples as samples
app = QApplication([]); panel = SidePanel(); some = samples()["stand"]
for text in sys.argv[1:]:
    for compact in (False, True):
        panel.render(replace(some, status=text, level=Level.ERROR, compact=compact))
        print("cut" if panel.footer.status.is_cut() else "fits", "small" if compact else "full", len(text), text)

"""Pictures of the small panel in the states with something in front.  small_now.py OUTDIR [also TEXT]"""
import sys
from dataclasses import replace
from pathlib import Path
from PySide6.QtWidgets import QApplication
from blackjack_coach.interfaces import Level
from blackjack_coach.ui import apply_theme
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples
app = QApplication.instance() or QApplication([])
apply_theme(app)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
OUT = "The table is out of sight. I am looking for it. If it looks different now, choose it again in the menu."
panel = SidePanel()
for name, state in panel_samples().items():
    hidden = any(h.hidden for h in state.hands)
    if state.question is None and not hidden: continue
    for trouble in (False, True):
        s = replace(state, compact=True)
        if trouble: s = replace(s, status=OUT, level=Level.ERROR)
        panel.render(s)
        panel.grab().save(str(out / f"{name}{'-trouble' if trouble else ''}.png"))

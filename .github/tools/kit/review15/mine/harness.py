"""Drives the real coach with the real panel, without a screen. The eyes are the stand-in of the app's own tests."""
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HOME = Path(tempfile.mkdtemp(prefix="bjc-rev15b-"))
os.environ["BLACKJACK_COACH_HOME"] = str(HOME)
sys.path.insert(0, os.getcwd())

from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv[:1])
from blackjack_coach.ui import apply_theme

apply_theme(app)
from blackjack_coach.app import brain as brain_module
from blackjack_coach.app import coach as coach_module
from blackjack_coach.app.coach import Coach
from blackjack_coach.app.eyes import Sighting
from blackjack_coach.config import AppConfig, UiConfig, VisionConfig
from blackjack_coach.interfaces import *
from tests.app.test_coach import TABLE, SameThread, ToldEyes, seen

brain_module.Worker = SameThread
coach_module.Worker = SameThread
QApplication.setDoubleClickInterval(0)


class Player:
    def __init__(self, config=None, mode=Mode.SCREEN, **more):
        config = config or AppConfig(vision=VisionConfig(calibration=TABLE))
        more.setdefault("choose_table", lambda panel: None)
        more.setdefault("ask_amount", lambda *_: None)
        more.setdefault("ask_yes", lambda *_: False)
        more.setdefault("ask_text", lambda *_: None)
        more.setdefault("eyes", ToldEyes())
        self.coach = Coach(config, **more)
        self.eyes = self.coach.eyes
        self.states = []
        self.coach.shown.connect(self.states.append)
        self.coach.start(mode)
        self.settled()

    def _complete(self):
        if not self.states or self.coach._due:
            return False
        last = self.states[-1]
        return self.coach.brain.ready and not last.edge_pending and not any(h.pending for h in last.hands)

    def settled(self, limit=20.0):
        self.coach.refresh_soon()
        end = time.monotonic() + limit
        while True:
            app.processEvents()
            if self._complete():
                return self.states[-1]
            if time.monotonic() > end:
                raise TimeoutError
            time.sleep(0.001)

    def do(self, *commands):
        for c in commands:
            self.coach.handle(c)
        return self.settled()

    def sees(self, *events, first_look=False):
        self.eyes.saw.emit(Sighting(tuple(events), first_look))
        return self.settled()

    def files(self):
        self.coach._files.submit(lambda: None).result(10)
        app.processEvents()
        return self.settled()

    def close(self):
        self.coach.close()


def texts(widget):
    """What can be read in a window, from top to bottom: (name of the part, text, is it cut off)."""
    from blackjack_coach.ui.parts import Text

    out = []
    for t in widget.findChildren(Text):
        if t.isVisible() and t.text():
            p = t.mapTo(widget, t.rect().topLeft())
            out.append((p.y(), p.x(), t.text(), t.is_cut()))
    return [(x[2], x[3]) for x in sorted(out)]

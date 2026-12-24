"""For ``test_scaling.py``: goes through every window in every state and prints what is wrong, as JSON.

A program of its own, because ``QT_SCALE_FACTOR`` only counts when a Qt program starts.
"""

import json

from PySide6.QtWidgets import QApplication, QLabel

from blackjack_coach.config import AppConfig
from blackjack_coach.interfaces import Rules, SurrenderRule
from blackjack_coach.ui import theme
from blackjack_coach.ui.pad import ManualPad
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.region import MonitorShot, RegionSelector, Step
from blackjack_coach.ui.samples import panel_samples, table_picture
from blackjack_coach.ui.settings import TABS, SettingsDialog

from .inspection import hard_to_read, overflow


def main() -> None:
    app = QApplication([])
    theme.apply_theme(app)
    problems: list[str] = []

    def note(where: str, found: list[str]) -> None:
        problems.extend(f"{where}: {problem}" for problem in found)

    panel, pad = SidePanel(), ManualPad()
    pad.set_rules(Rules(surrender=SurrenderRule.LATE))
    for name, state in panel_samples().items():
        for where, window in (("panel", panel), ("pad", pad)):
            window.render(state)
            window.grab()  # a window that was never shown is only laid out when it is painted
            cut = (panel.footer.status,) if window is panel else ()
            note(f"{where} {name}", overflow(window, may_be_cut=cut) + hard_to_read(window))

    selector = RegionSelector([MonitorShot(0, 0, 1280, 800, table_picture(1280, 800))])
    selector.current.resize(1280, 800)
    for step in Step:
        selector.current.grab()
        note(f"selector {step.name}", overflow(selector.current) + hard_to_read(selector.current))
        if step is not Step.MINE:
            selector.accept()

    dialog = SettingsDialog(AppConfig())
    for number, (name, _) in enumerate(TABS):
        dialog.tabs.setCurrentIndex(number)
        dialog.grab()
        area = dialog.tabs.widget(number)
        if area.horizontalScrollBar().maximum() or area.verticalScrollBar().maximum():
            problems.append(f"settings {name}: does not fit")
        for label in area.findChildren(QLabel):
            if label.isVisibleTo(area) and not label.wordWrap() and label.width() < label.sizeHint().width():
                problems.append(f"settings {name}: {label.text()!r} is cut")

    print(json.dumps({"scale": panel.devicePixelRatioF(), "problems": problems}))


if __name__ == "__main__":
    main()

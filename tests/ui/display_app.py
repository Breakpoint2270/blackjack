"""Small programs for ``test_display.py``: the real windows on a real X server, each in its own process.

    python -m tests.ui.display_app ROLE

What happens in a window is written to stdout, one JSON object per line. Lines on stdin are orders.
"""

import json
import sys
import threading

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit

from blackjack_coach import ui
from blackjack_coach.ui.samples import panel_samples, table_picture


def say(**facts) -> None:
    print(json.dumps(facts), flush=True)


class Orders(QObject):
    """Reads stdin on a thread and hands every line to the GUI thread."""

    came = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.came.emit(line.strip())


def other_program(orders: Orders):
    """Stands in for the simulator: a normal window of another program that takes typed text."""
    window = QPlainTextEdit()
    window.setWindowTitle("Other program")
    window.setGeometry(100, 100, 900, 600)
    window.textChanged.connect(lambda: say(typed=window.toPlainText()))
    window.show()
    return window


def coach(orders: Orders):
    """The panel and the pad. ``stream N`` renders N states, one every 5 ms."""
    panel, pad = ui.SidePanel(), ui.ManualPad()
    samples = list(panel_samples().values())
    panel.painted.connect(lambda version, t: say(painted=version))
    for name, window in (("panel", panel), ("pad", pad)):
        window.command.connect(lambda command, name=name: say(command=repr(command), by=name))
        window.moved.connect(lambda x, y, name=name: say(moved=[x, y], window=name))
    panel.render(samples[0])
    panel.show()
    panel.move(700, 40)
    pad.show()
    pad.move(440, 440)

    def stream(count: int) -> None:
        timer = QTimer(panel, interval=5)
        left = [count]

        def tick() -> None:
            state = samples[left[0] % len(samples)]
            panel.render(state)
            pad.render(state)
            left[0] -= 1
            if not left[0]:
                timer.stop()
                say(streamed=count)

        timer.timeout.connect(tick)
        timer.start()

    orders.came.connect(lambda order: stream(int(order.split()[1])))
    return panel, pad


def global_hotkeys(orders: Orders):
    """No window at all, only the listener. ``stop`` and ``start`` switch it."""
    keys = ui.GlobalHotkeys(lambda command: say(command=repr(command)))
    keys.failed.connect(lambda why: say(failed=why))

    def obey(order: str) -> None:
        if order == "stop":
            keys.stop()
        else:
            keys.start()
        say(running=keys.running)

    orders.came.connect(obey)
    obey("start")
    return keys


def calibration(orders: Orders):
    """A picture of a table on the screen, the panel in front of it, and ``calibrate`` on request."""
    table = QLabel()
    table.setWindowTitle("Simulator")
    table.setPixmap(QPixmap.fromImage(table_picture(1100, 700)))
    table.move(60, 40)
    table.show()
    panel = ui.SidePanel()
    panel.move(500, 60)
    panel.show()

    def go(_order: str) -> None:
        got = ui.calibrate(panel)
        region = None if got is None else [got.region.x, got.region.y, got.region.w, got.region.h]
        say(
            region=region,
            dealer=got and got.dealer_zone,
            mine=got and got.player_zone,
            panel=panel.isVisible(),
        )

    orders.came.connect(go)
    return table, panel


ROLES = {"other": other_program, "coach": coach, "hotkeys": global_hotkeys, "calibrate": calibration}


def main() -> None:
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    ui.apply_theme(app)
    orders = Orders()
    kept = ROLES[sys.argv[1]](orders)
    QTimer.singleShot(0, lambda: say(ready=sys.argv[1], platform=app.platformName()))
    app.exec()
    del kept


if __name__ == "__main__":
    main()

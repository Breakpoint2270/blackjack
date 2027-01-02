"""A blackjack table in a window, for trying out Blackjack Coach without the real simulator.

``python -m blackjack_coach.vision.mock_table`` deals from a real 8-deck shoe with real rules. It either plays
basic strategy by itself or waits for somebody to press Deal, Hit, Stand, Double and Split. It is play money
all the way down: there is nothing to win.

With ``--truth FILE`` it writes down what really happens, one JSON object per line, so that a test can compare
it with what the coach has seen. Each line carries ``mono``, the ``time.monotonic()`` of the first picture that
shows it. The first line, ``window``, says which part of the screen the table covers, in pixels. It is written
again if the window is moved. A click or a key that the table receives is written down as ``input``: the coach only
watches, so in a test there must be none.

The window shows the same scene that ``replay`` and ``evaluate`` use without a window. There the clock is
virtual, here it is the real one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from PySide6.QtCore import QEvent, QPoint, QPointF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QExposeEvent,
    QGuiApplication,
    QImage,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPaintEvent,
    QRasterWindow,
)

from ..interfaces import Rules
from .capture import units_captured
from .mock.looks import THEMES, random_look, themed_look
from .mock.play import mock_scene
from .mock.scene import Scene

#: Milliseconds from one look at the clock to the next.
_TICK = 15
#: The game never skips more than this at once. If the computer is busy, the game waits for it. Otherwise a card
#: could come and go without ever being painted.
_LONGEST_STEP = 0.1
#: Seconds between the window's appearance and the first card, so that it has reached its place on the screen,
#: and between the end of the game and the end of the program, so that the end can be seen.
_BEFORE, _AFTER = 0.4, 1.0

_INPUT = {
    QEvent.Type.MouseButtonPress,
    QEvent.Type.MouseButtonDblClick,
    QEvent.Type.Wheel,
    QEvent.Type.KeyPress,
    QEvent.Type.TouchBegin,
}


class TruthFile:
    """What really happened, as JSON lines. Without a file it writes nothing."""

    def __init__(self, path: Path | None) -> None:
        self._file: TextIO | None = path.open("w", encoding="utf-8") if path is not None else None

    def write(self, kind: str, data: dict[str, Any], mono: float) -> None:
        if self._file is not None:
            self._file.write(json.dumps({"type": kind, **data, "mono": mono}) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class TableWindow(QRasterWindow):
    """Shows a scene in real time and notes when each thing could first be seen."""

    def __init__(
        self, scene: Scene, truth: TruthFile, about: dict[str, Any] | None = None, *, start_after: float = 0.0
    ) -> None:
        super().__init__()
        self._scene = scene
        self._start_after = start_after
        self._truth = truth
        self._about = about or {}
        self._picture: QImage | None = None
        self._time = 0.0  # on the clock of the scene
        self._last_look: float | None = None  # on the real clock
        self._place: tuple[int, int, int, int] | None = None
        self._over = False
        self.setTitle("Blackjack table (play money)")
        ratio = self.devicePixelRatio()
        size = QSize(round(scene.pixels[0] / ratio), round(scene.pixels[1] / ratio))
        self.resize(size)
        self.setMinimumSize(size)
        self.setMaximumSize(size)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)

    # .. the clock ..

    def exposeEvent(self, event: QExposeEvent) -> None:
        super().exposeEvent(event)
        if self.isExposed() and not self._timer.isActive() and not self._over:
            QTimer.singleShot(round(1000 * _BEFORE), self._start)

    def _start(self) -> None:
        if self._place is None:
            self._say_where()
            QTimer.singleShot(round(1000 * self._start_after), self._begin)

    def _begin(self) -> None:
        if not self._over:
            self._last_look = time.monotonic()
            self._timer.start(_TICK)

    def _tick(self) -> None:
        now = time.monotonic()
        assert self._last_look is not None
        before = self._time
        self._time += min(now - self._last_look, _LONGEST_STEP)
        self._last_look = now
        line = self._scene.timeline
        line.advance(self._time)
        if line.moved(before, self._time):
            self._picture = None
            self.update()
        if line.finished_at is not None and self._time >= line.finished_at + _AFTER:
            self.close()

    # .. painting ..

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._picture is None:
            self._picture = self._draw()
        painter = QPainter(self)
        painter.drawImage(QPointF(0, 0), self._picture)
        painter.end()
        if self._last_look is not None:
            now = time.monotonic()
            for fact in self._scene.timeline.truth(self._time):
                data = dict(fact.data)
                kind = data.pop("type")
                if kind != "exit":  # that comes when the window closes
                    self._truth.write(kind, data, now)

    def _draw(self) -> QImage:
        pixels = self._scene.frame(self._time)
        height, width = pixels.shape[:2]
        image = QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()
        image.setDevicePixelRatio(self.devicePixelRatio())
        return image

    # .. the window ..

    def place(self) -> tuple[int, int, int, int]:
        """Left, top, width and height of the drawn table on the screen, in real pixels."""
        ratio = self.devicePixelRatio()
        corner, origin = self.mapToGlobal(QPoint(0, 0)), self.screen().geometry().topLeft()
        left = origin.x() + (corner.x() - origin.x()) * ratio
        top = origin.y() + (corner.y() - origin.y()) * ratio
        return round(left), round(top), *self._scene.pixels

    def _say_where(self) -> None:
        self._place = self.place()
        line = self._scene.timeline
        where = dict(zip("xywh", self._place, strict=True))
        zones = {"dealer_zone": list(line.dealer_zone), "player_zone": list(line.player_zone)}
        self._truth.write("window", {**where, **zones, **self._about}, time.monotonic())

    def moveEvent(self, event: QMoveEvent) -> None:
        super().moveEvent(event)
        if self._place is not None and self._place != self.place():
            self._say_where()

    def event(self, event: QEvent) -> bool:
        if event.type() in _INPUT:
            self._truth.write("input", {"what": event.type().name}, time.monotonic())
        return super().event(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        line = self._scene.timeline
        if line.interactive and event.button() == Qt.MouseButton.LeftButton:
            scale = self.devicePixelRatio() / self._scene.look.zoom
            line.press(event.position().x() * scale, event.position().y() * scale, self._time)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._over:
            self._over = True
            self._timer.stop()
            self._truth.write("exit", {}, time.monotonic())
            self._truth.close()
        super().closeEvent(event)


def _pair(text: str) -> tuple[int, int]:
    first, second = text.split(",")
    return int(first), int(second)


def _options(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.vision.mock_table",
        description="A play-money blackjack table for testing Blackjack Coach.",
    )
    parser.add_argument("--seed", type=int, default=1, help="decides cards, look and timing")
    parser.add_argument("--theme", choices=(*THEMES, "random"), default="classic", help="how it looks")
    parser.add_argument("--seats", type=int, choices=range(4), default=0, help="other players")
    parser.add_argument("--decks", type=int, default=8)
    parser.add_argument("--penetration", type=float, default=0.5, help="share dealt before the shuffle")
    parser.add_argument("--penetration-jitter", type=float, default=0.05, help="how much that varies")
    parser.add_argument("--shoes", type=int, default=0, help="stop after so many shoes (0: no limit)")
    parser.add_argument("--rounds", type=int, default=0, help="stop after so many rounds (0: no limit)")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 deals a card about every 0.6 s")
    parser.add_argument(
        "--animation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let cards slide and turn over, or simply show the next state of the game",
    )
    parser.add_argument(
        "--autoplay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="play basic strategy by itself, or wait for clicks on Deal, Hit, Stand, Double and Split",
    )
    parser.add_argument(
        "--decision-delay", type=float, default=1.0, help="thinking time before each move, in seconds"
    )
    parser.add_argument(
        "--start-after",
        type=float,
        default=0.0,
        help="seconds until the first card, to choose the table first",
    )
    parser.add_argument("--pos", type=_pair, metavar="X,Y", help="where the window goes")
    parser.add_argument("--size", type=_pair, metavar="W,H", default=(1100, 720), help="pixels of the table")
    parser.add_argument(
        "--times", type=float, default=1.0, help="so many times larger, as on a high-resolution screen"
    )
    parser.add_argument("--truth", type=Path, metavar="FILE", help="write what really happens as JSON lines")
    options = parser.parse_args(argv)
    if options.speed <= 0 or min(options.decision_delay, options.start_after) < 0:
        parser.error("--speed must be above 0, --decision-delay and --start-after not below it")
    if min(options.size) < 480:
        parser.error("--size must be at least 480,480")
    if options.times < 1:
        parser.error("--times must be at least 1")
    return options


def main(argv: Sequence[str] | None = None) -> int:
    options = _options(argv)
    # Fonts and pictures need the application object, and the look needs the fonts.
    if QGuiApplication.instance() is None:
        screenless = sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("QT_QPA_PLATFORM")
        )
        if screenless:
            print("The mock table needs a screen.", file=sys.stderr)
            return 2
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    try:
        rules = Rules(decks=options.decks, penetration=options.penetration)
    except ValueError as error:
        print(f"These rules do not work: {error}", file=sys.stderr)
        return 2
    if options.theme == "random":
        look = random_look(options.seed, seats=options.seats, max_hands=rules.max_split_hands)
    else:
        look = themed_look(options.theme, seed=options.seed, seats=options.seats)
    scene = mock_scene(
        options.seed,
        seats=options.seats,
        size=options.size,
        rules=rules,
        look=look,
        speed=options.speed,
        shoes=options.shoes,
        rounds=options.rounds,
        penetration_jitter=options.penetration_jitter,
        # A pause of so many real seconds, however fast the cards fly.
        decision_delay=options.decision_delay * options.speed,
        interactive=not options.autoplay,
        animated=options.animation,
        times=options.times,
    )
    about = {"theme": look.name, "seed": options.seed, "seats": options.seats, "decks": options.decks}
    window = TableWindow(scene, TruthFile(options.truth), about, start_after=options.start_after)
    if options.pos is not None:
        ratio, origin = units_captured(window.devicePixelRatio()), window.screen().geometry().topLeft()
        x, y = options.pos
        window.setFramePosition(
            QPoint(round(origin.x() + (x - origin.x()) / ratio), round(origin.y() + (y - origin.y()) / ratio))
        )
    window.show()
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

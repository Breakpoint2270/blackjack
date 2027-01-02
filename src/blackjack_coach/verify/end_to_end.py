"""Whole sessions with the real app, judged by what its panel painted and when.

``python -m blackjack_coach.verify.end_to_end`` starts the app as a user would and plays a shoe with it, first on
the screen and then with the pad alone:

* **screen**: the mock table deals in a window and a process of its own. The table is chosen in the region
  selector, with three boxes drawn a few pixels off, as a person draws them. From then on the app has nothing but
  pictures of the screen. If it asks something, it gets a truthful answer by a click on the button.
* **manual**: the same kind of game without any table. Cards, moves, new rounds and the shuffle are entered on
  the pad, partly by key and partly by mouse. Now and then the finger slips and the card is taken back.

``judge`` then compares every painted panel with the cards that were really dealt. The app works in a folder of
its own for this, so the user's settings and records stay as they are. On Linux without a screen it opens a
virtual one (Xvfb).

This is the only file that presses anything, and only in the app's own windows: here it plays the user.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEventLoop, QObject, QPoint, QRectF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from ..app.coach import Coach
from ..config import AppConfig, UiConfig
from ..interfaces import (
    Action,
    AppCommand,
    CardQuestion,
    Mode,
    Rules,
    ShuffleQuestion,
    Zone,
)
from ..vision.mock import game as g
from ..vision.mock.looks import THEMES
from .judge import FREEZE_LIMIT, Check, Witness, judge, moments, read_files

LEFT = Qt.MouseButton.LeftButton
#: Where the table stands, and its usual size.
TABLE_AT, TABLE = (20, 20), (1100, 720)
#: Seconds between the table's appearance and its first card. In this time it is chosen.
TO_CHOOSE = 4.0
#: A person needs so long to read a question.
TO_READ = 0.6


class EndToEndError(RuntimeError):
    """The session could not be played to its end."""


# -- What both modes need --


def rest(seconds: float) -> None:
    """Let the app run for a while. (``QTest.qWait`` would stop its threads: it keeps Python's lock.)"""
    loop = QEventLoop()
    QTimer.singleShot(round(1000 * seconds), loop.quit)
    loop.exec()


def wait_until(true: Callable[[], object], what: str, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not true():
        if time.monotonic() > deadline:
            raise EndToEndError(f"waited {seconds:.0f} seconds in vain for {what}")
        rest(0.01)


def beside_the_table(times: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Room for a table that is so many times larger than usual: size of the screen, places of panel and pad."""
    right, bottom = (round(at + times * side) for at, side in zip(TABLE_AT, TABLE, strict=True))
    return (right + 360, bottom + 60), (right + 40, 20), (right + 80, 560)


@contextmanager
def running_app(rules: Rules, times: float = 1.0) -> Iterator[tuple[Coach, Witness, Path]]:
    """The real app with fresh settings in a folder of its own, ready to advise."""
    before = os.environ.get("BLACKJACK_COACH_HOME")
    home = Path(tempfile.mkdtemp(prefix="bjc-end-to-end-"))
    os.environ["BLACKJACK_COACH_HOME"] = str(home)
    _, panel, pad = beside_the_table(times)
    coach = Coach(AppConfig(rules=rules, ui=UiConfig(panel_pos=panel, pad_pos=pad)))
    witness = Witness(coach)
    try:
        coach.start(Mode.MANUAL)
        wait_until(lambda: coach.brain.ready, "the maths", 180)
        witness.watch_the_pulse()
        yield coach, witness, home
    finally:
        witness.stop()
        coach.close()
        shutil.rmtree(home, ignore_errors=True)
        if before is None:
            del os.environ["BLACKJACK_COACH_HOME"]
        else:
            os.environ["BLACKJACK_COACH_HOME"] = before


def finish(coach: Coach, witness: Witness, home: Path, facts: list[dict], *, typed: bool) -> list[Check]:
    """Close the app, so that everything is on file, and compare."""
    witness.stop()
    coach.close()
    checks = judge(
        moments(facts, coach.config.rules.decks),
        witness.painted,
        read_files(home),
        coach.config,
        typed=typed,
    )
    pause = witness.longest_pause
    calm = f"never busy for longer than {1000 * pause:.0f} ms (limit {1000 * FREEZE_LIMIT:.0f} ms)"
    return [*checks, Check("window", pause < FREEZE_LIMIT, calm)]


# -- On the screen --


class Facts:
    """What a program writes to a file, one fact per line, while it is writing."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._read = 0  # bytes
        self._facts: list[dict[str, Any]] = []

    def look(self) -> list[dict[str, Any]]:
        """Everything that has happened so far."""
        if self._path.exists():
            with self._path.open("rb") as file:
                file.seek(self._read)
                new = file.read()
            complete = new[: new.rfind(b"\n") + 1]
            self._read += len(complete)
            self._facts += map(json.loads, complete.splitlines())
        return self._facts


class Table:
    """The mock table in its own process."""

    def __init__(self, options: argparse.Namespace, folder: Path) -> None:
        truth = folder / "truth.jsonl"
        self.look = Facts(truth).look
        more = ["--rounds", options.rounds] if options.rounds else ["--shoes", options.shoes]
        arguments = [
            "--seed", options.seed, "--theme", options.theme, "--seats", options.seats, *more,
            "--speed", options.speed, "--decision-delay", options.decision_delay, "--decks", options.decks,
            "--start-after", TO_CHOOSE, "--pos", ",".join(map(str, TABLE_AT)), "--truth", truth,
            "--animation" if options.animation else "--no-animation", "--times", options.times,
        ]  # fmt: skip
        command = [sys.executable, "-m", "blackjack_coach.vision.mock_table", *map(str, arguments)]
        self._process = subprocess.Popen(command)

    @property
    def running(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        if self.running:
            self._process.terminate()
        self._process.wait(10)


class Watcher(QObject):
    """The person in front of the screen: chooses the table and answers questions, truthfully."""

    def __init__(self, coach: Coach, witness: Witness, table: Table, seed: int) -> None:
        super().__init__()
        self._coach, self._witness, self._table = coach, witness, table
        self._random = random.Random(seed)
        self._question: object = None
        self._since = 0.0
        self._where: dict[int, tuple[int, int, Zone, int]] = {}  # card id: shoe, round, zone, place
        self.answered = 0
        self._timer = QTimer(self, interval=40)
        self._timer.timeout.connect(self._act)
        self._timer.start()

    def _act(self) -> None:
        sheets = [w for w in QApplication.topLevelWidgets() if w.isVisible() and hasattr(w, "shot")]
        if sheets:
            self._timer.stop()
            self._choose(sheets[0])
            self._timer.start()
        elif self._witness.painted:
            self._answer()

    def _choose(self, sheet: QWidget) -> None:
        """Draw the table, the dealer's area and my own, each time a few pixels off."""
        window = next(f for f in self._table.look() if f["type"] == "window")
        x, y, w, h = (window[k] for k in "xywh")

        def zone(part: Sequence[float]) -> tuple[float, float, float, float]:
            return x + part[0] * w, y + part[1] * h, x + part[2] * w, y + part[3] * h

        for box in ((x, y, x + w, y + h), zone(window["dealer_zone"]), zone(window["player_zone"])):
            self._drag(sheet, box)
            QTest.keyClick(sheet, Qt.Key.Key_Return)

    def _drag(self, sheet: Any, box: Sequence[float]) -> None:
        left, top, right, bottom = (side + self._random.randint(-5, 5) for side in box)
        shot = sheet.shot
        drawn = sheet.to_window(QRectF(left - shot.left, top - shot.top, right - left, bottom - top)).toRect()
        start, end = drawn.topLeft(), drawn.bottomRight()
        QTest.mousePress(sheet, LEFT, pos=start)
        for part in (0.3, 0.7, 1.0):
            QTest.mouseMove(sheet, start + QPoint(round(part * drawn.width()), round(part * drawn.height())))
        QTest.mouseRelease(sheet, LEFT, pos=end)

    def _answer(self) -> None:
        newest = self._witness.painted[-1]
        for zone, cards in (
            (Zone.DEALER, newest.state.dealer),
            (Zone.OTHER, newest.state.others),
            (Zone.PLAYER, [card for hand in newest.state.hands for card in hand.cards]),
        ):
            for place, card in enumerate(sorted(cards, key=lambda c: c.card_id)):
                self._where[card.card_id] = newest.shoe, newest.round, zone, place
        question = newest.state.question
        if question != self._question:
            self._question, self._since = question, time.monotonic()
        if question is None or time.monotonic() - self._since < TO_READ:
            return
        self._question, self._since = question, time.monotonic()
        card = self._coach.panel.question
        if isinstance(question, ShuffleQuestion):
            shuffles = sum(f["type"] == "shuffle" for f in self._table.look())
            QTest.mouseClick(card.yes if shuffles >= newest.shoe else card.no, LEFT)
        elif isinstance(question, CardQuestion):
            label = self._true_label(question.card_id)
            keys = [k for k in (*card.guesses, *card.others) if k.isVisible() and k.text() == label]
            QTest.mouseClick(keys[0] if keys else card.not_a_card, LEFT)
        self.answered += 1

    def _true_label(self, card_id: int) -> str | None:
        """What lay there. Cards come in the same order here and there. None: there is no such card."""
        if card_id not in self._where:
            return None
        shoe, number, zone, place = self._where[card_id]
        shoes = rounds = 1
        lying = []
        for fact in self._table.look():
            if fact["type"] == "shuffle":
                shoes, rounds = shoes + 1, 1
            elif fact["type"] == "round_end":
                rounds += 1
            elif fact["type"] == "card" and (shoes, rounds, fact["zone"]) == (shoe, number, zone):
                lying.append(fact["label"])
        return lying[place] if place < len(lying) else None


def on_the_screen(options: argparse.Namespace) -> list[Check]:
    with running_app(Rules(decks=options.decks), options.times) as (coach, witness, home):
        table = Table(options, home)
        try:
            wait_until(table.look, "the mock table")
            person = Watcher(coach, witness, table, options.seed)
            coach.handle(AppCommand.MODE_SCREEN)  # returns when the table is chosen
            if coach.mode is not Mode.SCREEN:
                raise EndToEndError("the table was not chosen")
            if any(f["type"] == "card" for f in table.look()):
                raise EndToEndError("choosing the table took so long that the game had begun")
            wait_until(lambda: not table.running, "the end of the game", 3600)
            rest(0.3)
        finally:
            table.close()
        facts = table.look()
        checks = finish(coach, witness, home, facts, typed=False)
        received = [f["what"] for f in facts if f["type"] == "input"]
        checks.append(Check("hands off", not received, f"the table received {len(received)} clicks and keys"))
        asked = len(witness.questions)
        checks.append(
            Check("questions", True, f"the app asked {asked} times and got {person.answered} answers")
        )
        return checks


# -- With the pad alone --


class Typist:
    """Plays a game on the pad like a person: looks at the panel, presses a key or a button, looks again."""

    KEYS = {1: "A", 10: "0"}
    MOVES = {
        Action.HIT: Qt.Key.Key_F1,
        Action.STAND: Qt.Key.Key_F2,
        Action.DOUBLE: Qt.Key.Key_F3,
        Action.SPLIT: Qt.Key.Key_F4,
    }

    def __init__(self, coach: Coach, witness: Witness, seed: int, pause: float) -> None:
        self._coach, self._witness, self._pause = coach, witness, pause
        self._pad = coach.pad
        self._random = random.Random(seed)
        self.facts: list[dict[str, Any]] = []
        self.slips = self.presses = 0
        self._hand = 0

    @property
    def _sees(self) -> Any:
        return self._witness.painted[-1].state

    def play(self, game: g.Game) -> None:
        self._pad.activateWindow()  # as a click on it would
        wait_until(self._pad.isActiveWindow, "the pad to get the keyboard")
        self._look_at_the_bet()
        steps = game.steps()
        answer: Action | None = None
        while True:
            try:
                step = steps.send(answer)
            except StopIteration:
                return
            answer = None
            match step:
                case g.Deal(owner=owner, hand=hand, card=card, face_up=True):
                    zone = {g.ME: Zone.PLAYER, g.DEALER: Zone.DEALER}.get(owner, Zone.OTHER)
                    self._card(zone, hand, card)
                case g.Reveal(card=card):
                    self._card(Zone.DEALER, 0, card)
                case g.Decide(hand=hand):
                    self._turn_to(hand)
                    answer = self._think(step)
                case g.Decision(hand=hand, cards=cards, dealer=dealer, action=action):
                    labels = [c.label for c in cards]
                    self._note("decision", hand=hand, cards=labels, dealer=dealer.label, action=action)
                    self._press(self.MOVES[action])
                case g.Split():
                    self._note("split")
                case g.EndRound():
                    self._look_at_the_bet()
                    mine = list(step.units[g.ME]), list(step.doubled[g.ME])
                    self._note("round_end", units=mine[0], doubled=mine[1])
                    self._press_or_click("N", self._pad.new_round)
                case g.Shuffle():
                    self._note("shuffle")
                    self._press_or_click("S", self._pad.shuffle)
                    self._look_at_the_bet()

    # .. what the hands do ..

    def _look_at_the_bet(self) -> None:
        """A bet is put down before the cards are dealt, so a person waits until one is suggested."""
        wait_until(lambda: self._sees.bet is not None and not self._sees.edge_pending, "a bet", 5)

    def _card(self, zone: Zone, hand: int, card: g.Card) -> None:
        if zone is Zone.PLAYER:
            self._turn_to(hand)
        if self._random.random() < 0.04:  # the finger slips
            self.slips += 1
            self._aim(zone)
            self._rank(card.value % 10 + 1)
            self._press_or_click("U", self._pad.undo)
            if zone is Zone.PLAYER:
                self._turn_to(hand)
        self._aim(zone)
        self._note("card", label=card.label, zone=str(zone))
        self._rank(card.value)

    def _aim(self, zone: Zone) -> None:
        if self._sees.target is not zone:
            key = {Zone.PLAYER: "P", Zone.DEALER: "D", Zone.OTHER: "O"}[zone]
            self._press_or_click(key, self._pad.targets[zone])

    def _turn_to(self, hand: int) -> None:
        """To the other hand after a split."""
        while len(self._sees.hands) > 1 and self._sees.active_hand != hand:
            self._press(Qt.Key.Key_Tab)

    def _rank(self, value: int) -> None:
        self._press_or_click(self.KEYS.get(value, str(value)), self._pad.ranks[value - 1])

    def _think(self, asked: g.Decide) -> Action:
        """Wait for the advice, and mostly take it."""

        def advice() -> Any:
            hands = self._sees.hands
            mine = hands[self._sees.active_hand] if hands else None
            return mine.advice if mine is not None and not mine.pending else None

        wait_until(advice, "advice", 5)
        if self._random.random() < 0.15:
            return self._random.choice(asked.options)
        return advice().best if advice().best in asked.options else Action.STAND

    def _press_or_click(self, key: str, button: QWidget) -> None:
        if self._random.random() < 0.5:
            self._press(key)
        else:
            self._do(lambda: QTest.mouseClick(button, LEFT))

    def _press(self, key: Any) -> None:
        self._do(lambda: QTest.keyClick(self._pad, key))

    def _do(self, action: Callable[[], None]) -> None:
        """Act, see what the panel makes of it, and pause for a moment."""
        self.presses += 1
        before = self._witness.painted[-1].state.version if self._witness.painted else 0
        action()
        wait_until(lambda: self._sees.version > before, "the panel to react", 5)
        rest(self._pause)

    def _note(self, kind: str, **more: Any) -> None:
        self.facts.append({"type": kind, "mono": time.monotonic(), **more})


def with_the_pad(options: argparse.Namespace) -> list[Check]:
    rules = Rules(decks=options.decks)
    with running_app(rules) as (coach, witness, home):
        wait_until(lambda: witness.painted, "the panel")
        style = g.HouseStyle(split_hands_filled_together=options.seed % 2 == 0)
        limits = {"rounds": options.rounds} if options.rounds else {"shoes": options.shoes}
        typist = Typist(coach, witness, options.seed, options.typing_pause)
        typist.play(g.Game(rules, style, seats=options.seats, seed=options.seed, **limits))
        rest(0.3)
        checks = finish(coach, witness, home, typist.facts, typed=True)
        says = f"{typist.presses} key presses and clicks, {typist.slips} slips taken back"
        return [*checks, Check("pad", True, says)]


# -- The program --


@contextmanager
def a_screen(wanted: bool, times: float) -> Iterator[None]:
    """A virtual screen, if there is none or if one is asked for."""
    linux = sys.platform.startswith("linux")
    if not linux or (os.environ.get("DISPLAY") and not wanted):
        yield
        return
    if not shutil.which("Xvfb"):
        raise EndToEndError("there is no screen, and Xvfb, which makes a virtual one, is not installed")
    read, write = os.pipe()
    size = "{}x{}x24".format(*beside_the_table(times)[0])
    server = subprocess.Popen(
        ["Xvfb", "-displayfd", str(write), "-screen", "0", size, "-nolisten", "tcp", "-noreset"],
        pass_fds=[write], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    os.close(write)
    try:
        with os.fdopen(read) as pipe:
            number = pipe.readline().strip()
        if not number:
            raise EndToEndError("Xvfb did not start")
        os.environ["DISPLAY"], os.environ["QT_QPA_PLATFORM"] = f":{number}", "xcb"
        yield
    finally:
        server.terminate()
        server.wait(10)


def _options(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.end_to_end",
        description="Plays whole shoes with the real app and checks everything it shows.",
    )
    parser.add_argument("--mode", choices=("screen", "manual", "both"), default="both")
    parser.add_argument("--seed", type=int, default=4_000_000, help="decides cards, look and timing")
    parser.add_argument("--shoes", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=0, help="stop after so many rounds instead")
    parser.add_argument("--decks", type=int, default=8)
    parser.add_argument("--seats", type=int, choices=range(4), default=0, help="other players")
    parser.add_argument("--json", type=Path, metavar="FILE", help="also write the results there")
    parser.add_argument("--own-screen", action="store_true", help="Linux: use a virtual screen in any case")
    screen = parser.add_argument_group("screen mode")
    screen.add_argument("--theme", choices=(*THEMES, "random"), default="classic")
    screen.add_argument("--animation", action=argparse.BooleanOptionalAction, default=True)
    screen.add_argument("--times", type=float, default=1.0, help="a table so many times larger than usual")
    screen.add_argument("--speed", type=float, default=1.0, help="1.0 deals a card about every 0.6 s")
    screen.add_argument("--decision-delay", type=float, default=1.2, help="seconds the player thinks")
    manual = parser.add_argument_group("manual mode")
    manual.add_argument("--typing-pause", type=float, default=0.12, help="seconds after every key or click")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    options = _options(argv)
    results = {}
    with a_screen(options.own_screen, options.times):
        app = QApplication.instance() or QApplication(sys.argv[:1])
        app.setQuitOnLastWindowClosed(False)
        from ..ui import apply_theme

        apply_theme(app)
        for mode, play in (("screen", on_the_screen), ("manual", with_the_pad)):
            if options.mode not in (mode, "both"):
                continue
            print(f"{mode.capitalize()} mode, {_describe(options, mode)}", flush=True)
            began = time.monotonic()
            checks = play(options)
            print(*checks, sep="\n")
            print(f"  played for {time.monotonic() - began:.0f} seconds\n", flush=True)
            results[mode] = [
                {"name": c.name, "passed": c.passed, "says": c.says, "notes": c.notes} for c in checks
            ]
    passed = all(c["passed"] for checks in results.values() for c in checks)
    if options.json is not None:
        options.json.write_text(
            json.dumps({"passed": passed, "seed": options.seed, "modes": results}, indent=1)
        )
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def _describe(options: argparse.Namespace, mode: str) -> str:
    length = f"{options.rounds} rounds" if options.rounds else f"{options.shoes} shoe(s)"
    about = f"seed {options.seed}, {length}, {options.seats} other players"
    if mode == "screen":
        size = "" if options.times == 1 else f" of {options.times:g} times the usual size"
        moves = "" if options.animation else " without animation"
        about += f", {options.theme} table{size}{moves}, speed {options.speed:g}"
    return about


if __name__ == "__main__":
    raise SystemExit(main())

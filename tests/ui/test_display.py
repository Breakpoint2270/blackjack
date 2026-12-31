"""What only a real window system can show: staying on top, leaving the focus alone, keys for other windows.

Every test here talks to its own X server (Xvfb) with a window manager (openbox) on it, never to the screen of
whoever runs the tests: keys and clicks sent by ``xdotool`` would otherwise land in their windows.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from blackjack_coach.interfaces import AddCard

pytestmark = pytest.mark.display

REPO = Path(__file__).resolve().parents[2]
TOOLS = ("Xvfb", "openbox", "xdotool", "xprop")


class Screen:
    """An X server of our own with openbox running on it."""

    def __init__(self, home: Path) -> None:
        missing = [tool for tool in TOOLS if not shutil.which(tool)]
        if missing:
            pytest.fail(f'these tests need {", ".join(missing)}; leave them out with -m "not display"')
        home.mkdir(exist_ok=True)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("QT_", "XDG_", "WAYLAND"))}
        self.env |= {"QT_QPA_PLATFORM": "xcb", "HOME": str(home), "PYTHONPATH": str(REPO)}
        self._processes: list[subprocess.Popen] = []

    def open(self) -> None:
        read, write = os.pipe()
        # Without -noreset the server starts afresh whenever its last client leaves. The first clients here are
        # the short calls of xprop below, and now and then such a restart threw out openbox while it came up.
        self._start(
            ["Xvfb", "-displayfd", str(write), "-screen", "0", "1280x800x24", "-nolisten", "tcp", "-noreset"],
            pass_fds=[write],
        )
        os.close(write)
        with os.fdopen(read) as pipe:
            number = pipe.readline().strip()  # Xvfb picks a free number and tells when it is ready
        assert number, "Xvfb did not start"
        self.env["DISPLAY"] = f":{number}"
        manager = self._start(["openbox", "--sm-disable"])

        def managed() -> bool:
            assert manager.poll() is None, "openbox gave up"
            return "window id" in self.run("xprop", "-root", "_NET_SUPPORTING_WM_CHECK")

        until(managed)

    def _start(self, command: list[str], **kwargs) -> subprocess.Popen:
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        process = subprocess.Popen(command, env=self.env, **{**quiet, **kwargs})
        self._processes.append(process)
        return process

    def run(self, *command: str) -> str:
        done = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=20)
        assert done.returncode == 0, f"{command}: {done.stderr}"
        return done.stdout

    def xdotool(self, *arguments: object) -> str:
        return self.run("xdotool", *map(str, arguments)).strip()

    def start(self, role: str) -> "Program":
        """One of the programs of ``display_app``."""
        process = self._start(
            [sys.executable, "-m", "tests.ui.display_app", role],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
        )  # fmt: skip
        return Program(process)

    def window(self, title: str) -> int:
        """The id of the visible window with exactly this title."""
        found: list[str] = []

        def look() -> bool:
            done = subprocess.run(
                ["xdotool", "search", "--onlyvisible", "--name", f"^{re.escape(title)}$"],
                env=self.env, capture_output=True, text=True, timeout=20,
            )  # fmt: skip
            found[:] = done.stdout.split()
            return bool(found)

        until(look)
        return int(found[-1])

    def active(self) -> int:
        return int(self.xdotool("getactivewindow"))

    def activate(self, window: int) -> None:
        self.xdotool("windowactivate", "--sync", window)
        until(lambda: self.active() == window)

    def stacking(self) -> list[int]:
        """All windows, the lowest first, as the window manager has them."""
        line = self.run("xprop", "-root", "_NET_CLIENT_LIST_STACKING")
        return [int(number, 16) for number in re.findall(r"0x[0-9a-f]+", line)]

    def state(self, window: int) -> str:
        return self.run("xprop", "-id", str(window), "_NET_WM_STATE")

    def drag(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        """Like a hand: a tiny movement first, and slow enough for a program to follow."""
        self.xdotool("mousemove", *start, "mousedown", 1, "sleep", 0.02)
        self.xdotool("mousemove", start[0] + 2, start[1] + 2, "sleep", 0.05)
        for part in range(1, 11):
            x, y = (round(a + (b - a) * part / 10) for a, b in zip(start, end, strict=True))
            self.xdotool("mousemove", x, y, "sleep", 0.01)
        self.xdotool("sleep", 0.05, "mouseup", 1)

    def close(self) -> None:
        """Stop what was started, the server last."""
        for process in reversed(self._processes):
            process.terminate()
        for process in self._processes:
            process.wait(timeout=20)


class Program:
    """A running program: orders go in, messages come out."""

    def __init__(self, process: subprocess.Popen) -> None:
        self.process = process
        self._lines: queue.Queue[dict] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        ready = self.wait_for("ready")
        assert ready["platform"] == "xcb"

    def _read(self) -> None:
        for line in self.process.stdout:
            self._lines.put(json.loads(line))

    def order(self, text: str) -> None:
        self.process.stdin.write(f"{text}\n")
        self.process.stdin.flush()

    def wait_for(self, what: str, timeout: float = 20) -> dict:
        """The next message that carries ``what``; others are passed over."""
        end = time.monotonic() + timeout
        while True:
            try:
                message = self._lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                pytest.fail(f"no {what!r} within {timeout} s")
            if what in message:
                return message

    def heard(self, quiet: float = 0.3) -> list[dict]:
        """Everything that was said, once it has been quiet for a moment."""
        messages = []
        while True:
            try:
                messages.append(self._lines.get(timeout=quiet))
            except queue.Empty:
                return messages


def until(true, timeout: float = 20) -> None:
    end = time.monotonic() + timeout
    while not true():
        assert time.monotonic() < end, "waited in vain"
        time.sleep(0.03)


@pytest.fixture
def screen(tmp_path):
    screen = Screen(tmp_path / "home")
    try:
        screen.open()
        yield screen
    finally:
        screen.close()


def test_on_top_and_out_of_the_way(screen):
    """The panel and the pad stay above the simulator and leave the keyboard to it, whatever they show."""
    other = screen.start("other")
    simulator = screen.window("Other program")
    screen.activate(simulator)

    coach = screen.start("coach")
    panel, pad = screen.window("Blackjack Coach"), screen.window("Blackjack Coach pad")
    for window in (panel, pad):
        assert "_NET_WM_STATE_ABOVE" in screen.state(window)
    assert "_NET_WM_STATE_ABOVE" not in screen.state(simulator)
    assert screen.active() == simulator, "opening our windows did not take the keyboard"

    screen.xdotool("windowraise", simulator)
    screen.activate(simulator)
    order = screen.stacking()
    assert order.index(simulator) < min(order.index(panel), order.index(pad))

    # The user keeps typing in the simulator while the panel changes 200 times a second.
    coach.order("stream 300")
    for _ in range(12):
        screen.xdotool("key", "x")
        assert screen.active() == simulator
    coach.wait_for("streamed")
    assert screen.active() == simulator
    assert screen.stacking() == order, "no window changed its place in the pile"
    assert other.heard()[-1] == {"typed": "x" * 12}, "every key arrived there"
    assert not [m for m in coach.heard() if "command" in m], "and none of them here"


def test_with_a_real_mouse_and_keyboard(screen):
    """Click, type and drag through the window system, not through Qt's test functions."""
    screen.start("other")
    coach = screen.start("coach")
    pad = screen.window("Blackjack Coach pad")
    screen.xdotool("mousemove", 440 + 118, 440 + 82, "click", 1)  # the "3" in the middle of the first row
    until(lambda: screen.active() == pad)
    assert coach.wait_for("command") == {"command": repr(AddCard(3)), "by": "pad"}
    screen.xdotool("key", "9", "d", "BackSpace", "Return", "Tab", "F1")
    assert [m["command"] for m in coach.heard() if "command" in m] == [
        repr(AddCard(9)),
        "SetTarget(zone=<Zone.DEALER: 'dealer'>)",
        "Undo()",
        "StartNewRound()",
        "NextHand()",
        "ReportAction(action=<Action.HIT: 'hit'>)",
    ]

    screen.drag((440 + 100, 440 + 14), (440 - 200, 440 - 86))  # by the free strip at the top
    moved = coach.wait_for("moved")
    assert moved["window"] == "pad"
    x, y = moved["moved"]
    assert abs(x - 140) <= 4 and abs(y - 340) <= 4
    assert not [m for m in coach.heard() if "command" in m]


def test_global_hotkeys_reach_us_through_another_window(screen):
    other = screen.start("other")
    screen.activate(screen.window("Other program"))
    hotkeys = screen.start("hotkeys")

    def works() -> bool:
        """Listening begins a moment after ``start``."""
        screen.xdotool("key", "ctrl+alt+6")
        return {"command": repr(AddCard(6))} in hotkeys.heard(0.2)

    until(works)
    hotkeys.heard()
    keys = ["ctrl+alt+5", "ctrl+alt+a", "ctrl+alt+0", "ctrl+alt+d", "ctrl+alt+BackSpace", "ctrl+alt+Return"]
    for key in keys:
        screen.xdotool("key", key)
    screen.xdotool("key", "5", "a", "ctrl+5", "alt+a")  # without both keys held it is none of our business
    screen.xdotool(
        "keydown", "ctrl", "keydown", "alt", "key", "7", "key", "8", "keyup", "alt", "keyup", "ctrl"
    )
    assert [m["command"] for m in hotkeys.heard(0.6) if "command" in m] == [
        repr(AddCard(5)),
        repr(AddCard(1)),
        repr(AddCard(10)),
        "SetTarget(zone=<Zone.DEALER: 'dealer'>)",
        "Undo()",
        "StartNewRound()",
        repr(AddCard(7)),
        repr(AddCard(8)),
    ]
    assert "5a" in other.heard()[-1]["typed"], "the other program still gets its keys"

    screen.xdotool("key", "Num_Lock")
    screen.xdotool("key", "ctrl+alt+79", "ctrl+alt+90")  # the keys 7 and 0 of the number pad
    screen.xdotool("keydown", "ctrl", "keydown", "alt", "keydown", "9", "sleep", 1)  # the system repeats it
    screen.xdotool("keyup", "9", "keyup", "alt", "keyup", "ctrl")
    assert [m["command"] for m in hotkeys.heard(0.6) if "command" in m] == [
        repr(AddCard(7)),
        repr(AddCard(10)),
        repr(AddCard(9)),
    ]

    hotkeys.order("stop")
    assert hotkeys.wait_for("running") == {"running": False}
    screen.xdotool("key", "ctrl+alt+5")
    assert hotkeys.heard(0.6) == []
    hotkeys.order("start")
    assert hotkeys.wait_for("running") == {"running": True}
    until(works)


class TestChooseTheTable:
    """The table picture covers (60, 40) to (1160, 740) of the screen."""

    @pytest.mark.parametrize("scale", ["1", "2"])
    def test_the_drawn_box_is_the_captured_region(self, screen, scale):
        """Also when the desktop is enlarged to 200%: positions here are pixels of the screen, always."""
        screen.env["QT_SCALE_FACTOR"] = scale
        program = screen.start("calibrate")
        screen.window("Simulator")
        panel = screen.window("Blackjack Coach")
        program.order("go")
        selector = screen.window("Choose the table")
        until(lambda: screen.active() == selector)
        assert "_NET_WM_STATE_FULLSCREEN" in screen.state(selector)
        assert panel not in screen.stacking(), "the panel is not in the picture"

        screen.drag((240, 50), (940, 650))  # begins behind the instructions at the top
        screen.xdotool("key", "Return")
        screen.drag((400, 180), (700, 290))
        screen.xdotool("key", "Return")
        screen.drag((440, 450), (690, 640))
        screen.xdotool("key", "Return")
        got = program.wait_for("region")
        assert got["region"] == pytest.approx([240, 50, 700, 600], abs=1)
        assert got["dealer"] == pytest.approx([160 / 700, 130 / 600, 460 / 700, 240 / 600], abs=0.003)
        assert got["mine"] == pytest.approx([200 / 700, 400 / 600, 450 / 700, 590 / 600], abs=0.003)
        assert got["panel"] is True, "the panel is back"

    def test_escape(self, screen):
        program = screen.start("calibrate")
        screen.window("Simulator")
        program.order("go")
        selector = screen.window("Choose the table")
        until(lambda: screen.active() == selector)
        screen.xdotool("key", "Escape")
        assert program.wait_for("region")["region"] is None

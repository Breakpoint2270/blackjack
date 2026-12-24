"""The real thing once: a window on a screen, pictures taken of that screen, and what the watcher makes of them.

It runs on a screen of its own (Xvfb), so that nothing else can cover the window.
"""

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, CardRetracted, CardSeen, NewRound, Rect, Zone
from blackjack_coach.vision import ScreenGrabber, TableWatcher

pytestmark = pytest.mark.display

WIDTH, HEIGHT = 1280, 800


@pytest.fixture
def screen(monkeypatch):
    """An X server of our own; the environment points to it."""
    if not shutil.which("Xvfb"):
        pytest.fail('this test needs Xvfb; leave it out with -m "not display"')
    read, write = os.pipe()
    server = subprocess.Popen(
        ["Xvfb", "-displayfd", str(write), "-screen", "0", f"{WIDTH}x{HEIGHT}x24", "-nolisten", "tcp", "-noreset"],
        pass_fds=[write], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    os.close(write)
    with os.fdopen(read) as pipe:
        number = pipe.readline().strip()  # Xvfb picks a free number and tells it when it is ready
    assert number, "Xvfb did not start"
    monkeypatch.setenv("DISPLAY", f":{number}")
    yield
    server.terminate()
    server.wait(10)


def facts_in(path) -> list[dict]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


def test_cards_on_a_real_screen_are_all_counted_once(screen, tmp_path):
    truth = tmp_path / "truth.jsonl"
    options = (
        "--seed", "7", "--theme", "classic", "--rounds", "3", "--speed", "1.6", "--decision-delay", "0.3",
        "--pos", "90,40", "--truth", str(truth),
    )  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("QT_")} | {"QT_QPA_PLATFORM": "xcb"}
    table = subprocess.Popen(
        [sys.executable, "-m", "blackjack_coach.vision.mock_table", *options],
        env=env, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        until = time.monotonic() + 20
        while not (facts := facts_in(truth)):
            assert table.poll() is None and time.monotonic() < until, "the table did not open"
            time.sleep(0.02)
        window = facts[0]
        assert (window["type"], window["x"], window["y"]) == ("window", 90, 40)
        region = Rect(window["x"], window["y"], window["w"], window["h"])
        calibration = Calibration(region, tuple(window["dealer_zone"]), tuple(window["player_zone"]))
        watcher, events, reported_at = TableWatcher(calibration, VisionConfig()), [], {}
        with ScreenGrabber() as grabber:
            while table.poll() is None:
                begin = time.monotonic()
                for event in watcher.process(grabber.grab(region), begin):
                    events.append(event)
                    if isinstance(event, CardSeen):
                        reported_at[len(events)] = time.monotonic()
                time.sleep(max(0.0, 1 / 15 - (time.monotonic() - begin)))
    finally:
        if table.poll() is None:
            table.terminate()
        _, errors = table.communicate(timeout=10)
    assert table.returncode == 0, errors

    facts = facts_in(truth)
    assert facts[-1]["type"] == "exit"
    dealt = [f for f in facts if f["type"] == "card"]
    seen = [e for e in events if isinstance(e, CardSeen)]
    assert not [e for e in events if isinstance(e, CardRetracted)]
    assert [(f["label"], Zone(f["zone"])) for f in dealt] == [(e.label, e.zone) for e in seen]
    assert sum(isinstance(e, NewRound) for e in events) == 3
    # From the first picture that shows a card at rest to the report. The goal is 0.4 s; 1 s is what the user
    # is promised, and all that a busy test machine can be held to.
    waits = [there - fact["mono"] for fact, there in zip(dealt, reported_at.values(), strict=True)]
    assert max(waits) < 1.0 and np.median(waits) < 0.4


def test_the_region_may_reach_beyond_the_screen(screen):
    with ScreenGrabber() as grabber:
        picture = grabber.grab(Rect(-30, -20, 100, 60))
        assert picture.shape == (60, 100, 3) and picture.dtype == np.uint8 and not picture[:20].any()
        assert grabber.grab(Rect(WIDTH + 5, 0, 40, 30)).shape == (30, 40, 3)
        assert grabber.grab(Rect(WIDTH - 10, HEIGHT - 10, 40, 30)).shape == (30, 40, 3)

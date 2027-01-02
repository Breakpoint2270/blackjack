"""Pictures of the screen, on monitors that this computer does not have."""

import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.vision import NotOnScreen, ScreenGrabber
from blackjack_coach.vision import capture as capture_module
from blackjack_coach.vision.capture import share_on_screen


def monitor(left: int, top: int, width: int, height: int) -> dict[str, int]:
    return {"left": left, "top": top, "width": width, "height": height}


WIDE, SMALL = monitor(0, 0, 1920, 1080), monitor(-1280, 200, 1280, 720)


class Shot:
    def __init__(self, place: dict[str, int], brightness: int) -> None:
        self.width, self.height = place["width"], place["height"]
        self.raw = np.full((self.height, self.width, 4), brightness, np.uint8).tobytes()


class Screens:
    """Stands in for mss. As the real one, it asks for the monitors once, when it is created."""

    plugged_in = (WIDE, SMALL)
    brightness = 90
    in_use = 0

    def __init__(self) -> None:
        type(self).in_use += 1
        left = min(m["left"] for m in self.plugged_in)
        top = min(m["top"] for m in self.plugged_in)
        right = max(m["left"] + m["width"] for m in self.plugged_in)
        bottom = max(m["top"] + m["height"] for m in self.plugged_in)
        self.monitors = [monitor(left, top, right - left, bottom - top), *self.plugged_in]

    def grab(self, place: dict[str, int]) -> Shot:
        x, y = place["left"] + place["width"] // 2, place["top"] + place["height"] // 2
        lit = any(
            m["left"] <= x < m["left"] + m["width"] and m["top"] <= y < m["top"] + m["height"]
            for m in self.plugged_in
        )
        return Shot(place, self.brightness if lit else 0)

    def close(self) -> None:
        type(self).in_use -= 1

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()


@pytest.fixture
def screens(monkeypatch):
    class Mine(Screens):
        pass

    monkeypatch.setattr(capture_module.mss, "MSS", Mine)
    return Mine


@pytest.mark.parametrize(
    ("region", "share"),
    [
        (Rect(100, 100, 800, 600), 1.0),
        (Rect(-400, 300, 800, 400), 1.0),  # half on each
        (Rect(1520, 100, 800, 600), 0.5),
        (Rect(-1280, 0, 100, 400), 0.5),  # next to the wide one there is nothing at the top
        (Rect(5000, 100, 800, 600), 0.0),
    ],
)
def test_the_share_of_a_region_that_is_on_a_screen(region, share):
    assert share_on_screen(region, (WIDE, SMALL)) == pytest.approx(share)


def test_a_table_on_the_other_monitor(screens):
    with ScreenGrabber() as grabber:
        picture = grabber.grab(Rect(-1000, 300, 600, 400))
    assert picture.shape == (400, 600, 3) and (picture == 90).all()


def test_an_unplugged_monitor_is_reported(screens):
    table = Rect(-1000, 300, 600, 400)
    with ScreenGrabber() as grabber:
        grabber.grab(table)
        screens.plugged_in = (WIDE,)
        with pytest.raises(NotOnScreen, match="choose it again in the menu"):
            grabber.grab(table)
    with ScreenGrabber() as grabber, pytest.raises(NotOnScreen):
        grabber.grab(table)


def test_a_black_window_on_the_screen_is_no_trouble(screens):
    screens.brightness = 0
    with ScreenGrabber() as grabber:
        for _ in range(3):
            assert not grabber.grab(Rect(100, 100, 600, 400)).any()


def test_a_region_that_hangs_over_the_edge_is_black_there(screens):
    with ScreenGrabber() as grabber:
        picture = grabber.grab(Rect(1720, 100, 400, 300))
    assert (picture[:, :200] == 90).all() and not picture[:, 200:].any()


def test_the_monitors_are_not_looked_up_for_every_black_picture(screens, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(capture_module.time, "monotonic", lambda: now[0])
    screens.brightness = 0
    made = []
    make = screens.__init__
    monkeypatch.setattr(screens, "__init__", lambda self: made.append(1) or make(self))
    with ScreenGrabber() as grabber:
        for _ in range(60):
            grabber.grab(Rect(100, 100, 600, 400))
            now[0] += 1 / 15
    assert len(made) == 1 + 2, "4 seconds, looked up every 2"


def test_all_screens_are_known_one_by_one(screens):
    with ScreenGrabber() as grabber:
        assert grabber.screens() == [Rect(0, 0, 1920, 1080), Rect(-1280, 200, 1280, 720)]


def test_a_screen_that_is_plugged_in_later_is_known_when_all_are_searched(screens):
    screens.plugged_in = (WIDE,)
    with ScreenGrabber() as grabber:
        grabber.grab(Rect(100, 100, 600, 400))
        screens.plugged_in = (WIDE, SMALL)
        assert grabber.screens() == [Rect(0, 0, 1920, 1080), Rect(-1280, 200, 1280, 720)]
        assert (grabber.grab(Rect(-1000, 300, 600, 400)) == 90).all(), "it takes pictures of it, too"
        assert screens.in_use == 1, "each of them keeps something of the system for itself"
    assert screens.in_use == 0


def test_a_screen_that_has_become_larger_is_seen_to_its_new_edge(screens):
    """What lies beyond the old one is black at first. Then the screen is looked up, and the next picture is right."""
    screens.plugged_in = (monitor(0, 0, 1280, 720),)
    with ScreenGrabber() as grabber:
        grabber.grab(Rect(100, 100, 600, 400))
        screens.plugged_in = (WIDE,)
        beyond = Rect(1300, 300, 600, 400)
        assert not grabber.grab(beyond).any()
        assert (grabber.grab(beyond) == 90).all()


def test_a_grabber_that_finds_no_screen_any_more_is_still_closed_once(screens, monkeypatch):
    """While a monitor is being plugged in, the system may fail for a moment."""
    with pytest.raises(OSError, match="no display"), ScreenGrabber() as grabber:
        monkeypatch.setattr(screens, "__init__", lambda self: (_ for _ in ()).throw(OSError("no display")))
        grabber.screens()
    assert screens.in_use == 0

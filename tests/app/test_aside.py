"""Where the panel and the pad go when they lie on the table."""

from itertools import pairwise

import pytest
from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtWidgets import QWidget

from blackjack_coach.app.aside import beside, in_window_units, step_aside
from blackjack_coach.app.coach import on_screen
from blackjack_coach.interfaces import Calibration, Rect
from blackjack_coach.vision import capture

FULL_HD = QRect(0, 0, 1920, 1040)  # without the task bar
PANEL, SMALL, PAD = QSize(300, 692), QSize(300, 238), QSize(336, 420)
DEALER, MINE = (0.3, 0.05, 0.7, 0.4), (0.25, 0.5, 0.75, 0.95)


def table(x, y, w, h) -> Calibration:
    return Calibration(Rect(x, y, w, h), DEALER, MINE)


def covered(window: QRect, place: QRectF) -> float:
    both = place & QRectF(window)
    return max(0.0, both.width()) * max(0.0, both.height())


def cards(where: Calibration) -> list[QRectF]:
    r = where.region
    return [
        QRectF(r.x + left * r.w, r.y + top * r.h, (right - left) * r.w, (bottom - top) * r.h)
        for left, top, right, bottom in (DEALER, MINE)
    ]


def whole(where: Calibration) -> QRectF:
    return QRectF(where.region.x, where.region.y, where.region.w, where.region.h)


def go(window: QRect, where: Calibration, *others: QRect, area=FULL_HD, **more) -> QRect:
    return QRect(beside(window, area, where, others, **more), window.size())


@pytest.mark.parametrize("size", [PANEL, SMALL, PAD], ids=["panel", "small panel", "pad"])
@pytest.mark.parametrize("x", [420, 900, 1300])
def test_it_goes_just_beside_the_table(size, x):
    where = table(500, 100, 900, 800)
    now = QRect(QPoint(x, 150), size)
    then = go(now, where, all_of_it=True)
    assert not covered(then, whole(where)) and FULL_HD.contains(then)
    right = then.left() >= 1400
    assert right == (x + size.width() / 2 > 950), "to the nearer side"
    assert then.top() == 150, "no further than needed"
    assert (then.left() - 1400 if right else 500 - then.right() - 1) == 12


def test_it_stays_where_it_covers_nothing():
    now = QRect(QPoint(1608, 12), PANEL)
    assert go(now, table(500, 100, 900, 800), all_of_it=True) == now


def test_it_only_gives_way_to_the_other_players_when_the_table_is_chosen():
    where = table(100, 100, 1500, 850)
    now = QRect(QPoint(1400, 120), PANEL)  # on the right of the table, where nobody of us sits
    assert go(now, where) == now
    assert not covered(go(now, where, all_of_it=True), whole(where))


def test_without_any_room_beside_the_table_the_cards_come_first():
    where = table(0, 0, 1920, 1040)
    now = QRect(QPoint(800, 200), PANEL)
    then = go(now, where)
    assert not any(covered(then, place) for place in cards(where))
    assert then.top() == 200 and FULL_HD.contains(then)
    assert go(then, where) == then


def test_it_does_not_go_back_and_forth():
    """On a table as large as the screen every place beside the cards is as good as the other."""
    where = table(0, 0, 1920, 1040)
    for x in (12, 100, 1500, 1608):
        now = QRect(QPoint(x, 12), PANEL)
        assert go(now, where, all_of_it=True) == now


def test_it_does_not_lie_down_on_another_window_of_ours():
    where = table(340, 100, 1240, 800)
    pad = QRect(QPoint(0, 200), PAD)
    then = go(QRect(QPoint(360, 200), PANEL), where, pad)
    assert not then.intersects(pad) and not covered(then, whole(where))
    # and if it lies on one, it goes
    panel = QRect(QPoint(1600, 40), PANEL)
    then = go(QRect(QPoint(1584, 60), PAD), where, panel)
    assert not then.intersects(panel) and not any(covered(then, place) for place in cards(where))


def test_on_a_small_screen_it_covers_as_little_as_it_can():
    """1280 x 720 is what a laptop has left at 150%. The panel is taller than the room above the task bar."""
    area, where = QRect(0, 0, 1280, 680), table(140, 90, 1000, 590)
    now = QRect(QPoint(968, 0), PANEL)  # covers the right of my cards, which end at 890: no, it does not
    assert go(now, where) == now
    on_my_cards = QRect(QPoint(700, 0), PANEL)
    then = go(on_my_cards, where, area=area)
    assert then.top() == 0 and then.left() >= 0 and then.right() < 1280
    assert not any(covered(then, place) for place in cards(where))


def test_a_little_better_is_not_worth_a_move():
    where = table(4, 0, 1912, 1040)
    now = QRect(QPoint(1500, 12), PANEL)
    assert go(now, where, all_of_it=True) == now


@pytest.mark.parametrize(
    "area", [QRect(0, 0, 1920, 1040), QRect(1920, 200, 1280, 680), QRect(-1600, 0, 1600, 860)]
)
def test_it_stays_on_its_screen_wherever_the_table_is(area):
    for n, (x, y) in enumerate([(-200, -100), (0, 0), (300, 150), (700, 400)]):
        where = table(area.x() + x, area.y() + y, 500 + 200 * n, 400 + 100 * n)
        for left in range(0, area.width() - 300, 130):
            now = QRect(area.topLeft() + QPoint(left, 10), SMALL)
            then = go(now, where, area=area, all_of_it=True)
            assert area.contains(then)
            assert covered(then, whole(where)) <= covered(now, whole(where)) or not any(
                covered(then, place) for place in cards(where)
            )


@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("origin", [QPoint(0, 0), QPoint(1920, 0), QPoint(-2560, 300)])
def test_the_table_is_measured_in_pixels_and_windows_in_larger_units(ratio, origin):
    """Windows calls 150% what is 1.5 here. The top left corner of a screen is the same in both."""
    there = in_window_units(table(origin.x() + 300, origin.y() + 150, 900, 600), origin, ratio).region
    assert there.x - origin.x() == 300 / ratio and there.y - origin.y() == 150 / ratio
    assert (there.w, there.h) == (900 / ratio, 600 / ratio)


class Sharp(QWidget):
    """A window on a screen that has two pixels where others have one."""

    def devicePixelRatioF(self) -> float:
        return 2.0


@pytest.fixture(params=[True, False], ids=["on a Mac", "elsewhere"])
def sharp(request, qtbot, monkeypatch):
    """The window, and how many units of the captured screen one of its own is. A Mac captures in the units of its
    windows, whatever the number of pixels."""
    monkeypatch.setattr(capture, "IN_POINTS", request.param)
    window = Sharp(None, Qt.WindowType.FramelessWindowHint)
    qtbot.addWidget(window)
    window.setGeometry(100, 80, 300, 240)
    window.show()
    return window, 1 if request.param else 2


def test_where_a_window_is_in_the_picture_of_the_screen(sharp):
    window, times = sharp
    place = on_screen(window)
    assert (place.x, place.y) == (100 * times, 80 * times)
    assert 0 <= place.w - 300 * times <= 2 and 0 <= place.h - 240 * times <= 2


def test_it_leaves_the_cards_on_a_sharp_screen_too(sharp):
    window, times = sharp
    assert step_aside(window, table(90 * times, 60 * times, 400 * times, 300 * times), [], all_of_it=True)
    assert not covered(window.geometry(), QRectF(90, 60, 400, 300))


def test_it_stays_beside_the_table_on_a_sharp_screen_too(sharp):
    window, times = sharp
    assert not step_aside(
        window, table(450 * times, 80 * times, 300 * times, 300 * times), [], all_of_it=True
    )
    assert window.pos() == QPoint(100, 80)


def test_moving_again_and_again_comes_to_an_end():
    """Whatever it finds best it still finds best when it is there."""
    where = table(250, 60, 1300, 900)
    pad = QRect(QPoint(1572, 560), PAD)
    spots = [QPoint(x, y) for x in range(0, 1600, 200) for y in (0, 150, 340)]
    for spot in spots:
        now = QRect(spot, PANEL)
        places = [now]
        for _ in range(3):
            places.append(go(places[-1], where, pad, all_of_it=True))
        assert all(a == b for a, b in pairwise(places[1:])), spot

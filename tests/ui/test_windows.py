"""What the panel and the pad have in common as windows: on top, movable, remembered, polite."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from blackjack_coach.ui.windows import ToolWindow

LEFT_BUTTON = Qt.MouseButton.LeftButton
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def window(shown):
    window = ToolWindow("Test")
    window.setFixedSize(200, 100)
    window.move(300, 300)
    return shown(window)


def test_stays_on_top_without_a_frame_and_without_taking_the_keyboard(window):
    flags = window.windowFlags()
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.FramelessWindowHint
    assert window.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)


def test_drag_anywhere_that_is_not_a_control(window, qtbot):
    with qtbot.waitSignal(window.moved) as moved:
        QTest.mousePress(window, LEFT_BUTTON, pos=QPoint(20, 20))
        QTest.mouseMove(window, QPoint(60, 50))
        QTest.mouseMove(window, QPoint(21, 22))  # once it moves it follows every pixel
        QTest.mouseRelease(window, LEFT_BUTTON, pos=QPoint(20, 20))
    assert window.pos() == QPoint(341, 332)
    assert moved.args == [341, 332]


def test_a_click_is_not_a_drag(window, qtbot):
    QTest.mousePress(window, LEFT_BUTTON, pos=QPoint(20, 20))
    QTest.mouseMove(window, QPoint(21, 21))
    QTest.mouseRelease(window, LEFT_BUTTON, pos=QPoint(21, 21))
    assert window.pos() == QPoint(300, 300)


def test_move_by_keyboard(window, qtbot):
    with qtbot.waitSignal(window.moved) as moved:
        QTest.keyClick(window, Qt.Key.Key_Right, CTRL)
        QTest.keyClick(window, Qt.Key.Key_Down, CTRL)
        QTest.keyClick(window, Qt.Key.Key_Down, CTRL)
        QTest.keyClick(window, Qt.Key.Key_Left, CTRL | Qt.KeyboardModifier.ShiftModifier)
    assert window.pos() == QPoint(300 + 16 - 1, 300 + 32)
    assert moved.args == [315, 332], "one report for a whole move, when the window has come to rest"


def test_giving_way_is_only_for_now(window, qtbot):
    """Nobody is told that it stands somewhere else, or it would open there the next time."""
    QTest.qWait(300)  # it has come to rest where it was put
    with qtbot.assertNotEmitted(window.moved, wait=400):
        window.give_way(QPoint(40, 50))
    assert window.pos() == QPoint(40, 50) and window.own_place == QPoint(300, 300)
    window.give_way(QPoint(90, 50))
    assert window.own_place == QPoint(300, 300)
    window.give_way(QPoint(300, 300))
    assert window.pos() == window.own_place == QPoint(300, 300)


def test_where_the_user_moves_it_then_is_its_own_place(window, qtbot):
    with qtbot.waitSignal(window.moved):
        window.move(301, 300)
    window.give_way(QPoint(40, 50))
    with qtbot.waitSignal(window.moved) as moved:
        QTest.keyClick(window, Qt.Key.Key_Right, CTRL)
    assert moved.args == [56, 50] and window.own_place == QPoint(56, 50)
    with qtbot.waitSignal(window.moved):
        QTest.keyClick(window, Qt.Key.Key_Left, CTRL)
    assert window.own_place == QPoint(40, 50), "now this is where the user wants it"


def test_a_screen_with_larger_units_may_put_it_a_little_beside(window, qtbot):
    window.give_way(QPoint(40, 50))
    window.move(41, 49)
    assert window.own_place == QPoint(300, 300)


def test_close_by_keyboard(window, qtbot):
    QTest.keyClick(window, Qt.Key.Key_W, CTRL)
    qtbot.waitUntil(lambda: not window.isVisible())


class TestPlace:
    def test_goes_where_it_was_left(self, window):
        window.place((40, 60))
        assert window.pos() == QPoint(40, 60)

    @pytest.mark.parametrize("saved", [None, (5000, 60), (40, -400), (-190, 60)])
    def test_goes_to_its_corner_when_the_old_place_is_gone(self, window, saved):
        """The second monitor may be unplugged by now. The window must stay within reach."""
        window.place(saved)
        area = window.screen().availableGeometry()
        assert area.contains(window.geometry())
        assert window.geometry().right() > area.right() - 20

    def test_does_not_land_on_another_window_of_ours(self, window, shown):
        other = ToolWindow("Other")
        other.setFixedSize(200, 100)
        shown(other)
        window.place(None)
        other.place(None)
        assert not other.geometry().intersects(window.geometry())

    def test_where_there_is_no_free_corner_it_covers_as_little_as_it_can(self, window, shown):
        area = window.screen().availableGeometry()
        for title in ("One", "Two"):  # side by side, from the right
            tall = ToolWindow(title)
            tall.setFixedSize(300, area.height() - 40)
            window.move(0, 0)
            shown(tall).place(None)
        window.place(None)
        assert area.contains(window.geometry()) and window.x() < area.left() + 20

    def test_it_would_rather_cover_the_place_of_a_window_that_is_not_shown(self, window, shown):
        area = window.screen().availableGeometry()
        hidden, tall = ToolWindow("Hidden"), ToolWindow("Shown")
        for one, left in (
            (hidden, area.left()),
            (tall, area.center().x()),
        ):  # together they take up all there is
            one.setFixedSize(area.width() // 2, area.height())
            shown(one).move(left, area.top())
        hidden.hide()
        window.place(None)
        assert not window.geometry().intersects(tall.geometry())

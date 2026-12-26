"""The region selector: what the user draws must be what gets captured, on any monitor and at any scale."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from blackjack_coach.interfaces import Calibration, DetectedCard, Rect, Zone
from blackjack_coach.ui import region
from blackjack_coach.ui.pad import ManualPad
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.region import WORDS, MonitorShot, RegionSelector, Step, calibrate, take_shots
from blackjack_coach.ui.samples import table_picture

from .inspection import hard_to_read, overflow, texts, unnamed

LEFT_BUTTON = Qt.MouseButton.LeftButton
KEY = Qt.Key
CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


TABLE = (100, 100, 700, 580)  # drawn around 600 x 480 pixels of the made-up monitor
OFFERED = ((0.05, 0.0, 0.95, 0.4), (0.2, 0.4, 0.8, 1.0))


def card(label, x, y):
    """A card whose rank lies at (x, y) of the chosen table."""
    return DetectedCard(Rect(x - 5, y - 10, 10, 20), label, 1.0, Zone.OTHER)


SEEN = (card("2", 300, 60), card("9", 250, 360), card("A", 320, 360))


class Look:
    """Stands in for the recogniser: what it sees on the chosen table and which boxes it offers."""

    def __init__(self, cards=SEEN, zones=OFFERED):
        self.cards, self.zones = cards, zones
        self.seen = []

    def __call__(self, picture, dealer, mine):
        self.seen.append(picture.shape)
        return self.cards, self.zones


def shot(left=0, top=0, width=800, height=600, scale=1):
    """A monitor at (left, top) whose picture has ``scale`` pixels per unit."""
    return MonitorShot(left, top, width, height, table_picture(width * scale, height * scale))


@pytest.fixture
def select(qapp):
    """Open the selector on made-up monitors. Each window is as large as its monitor."""
    opened = []

    def select(*shots, start_on=0, look=None):
        selector = RegionSelector(shots, start_on, look=look)
        selector.results = []
        selector.finished.connect(selector.results.append)
        for sheet, monitor in zip(selector.sheets, shots, strict=True):
            sheet.resize(monitor.width, monitor.height)
            sheet.show()
        selector.refresh()
        opened.append(selector)
        return selector

    yield select
    for selector in opened:
        selector.cancel()  # does nothing if it is over already


def drag(sheet, start, end):
    QTest.mousePress(sheet, LEFT_BUTTON, pos=QPoint(*start))
    middle = QPoint((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
    QTest.mouseMove(sheet, middle)
    QTest.mouseMove(sheet, QPoint(*end))
    QTest.mouseRelease(sheet, LEFT_BUTTON, pos=QPoint(*end))


def press(selector, *keys, modifier=Qt.KeyboardModifier.NoModifier):
    for key in keys:
        QTest.keyClick(selector.current, key, modifier)


def box_of(selector):
    box = selector.selection.box(selector.selection.step)
    return (box.x(), box.y(), box.width(), box.height())


def fractions(box, table):
    (left, top, right, bottom), (x, y, x2, y2) = box, table
    w, h = x2 - x, y2 - y
    return ((left - x) / w, (top - y) / h, (right - x) / w, (bottom - y) / h)


class TestTheThreeSteps:
    def test_by_mouse(self, select):
        selector = select(shot())
        sheet = selector.sheets[0]
        drag(sheet, (100, 100), (700, 580))
        press(selector, KEY.Key_Return)
        drag(sheet, (250, 120), (550, 220))
        press(selector, KEY.Key_Return)
        drag(sheet, (530, 530), (260, 380))  # from the lower right to the upper left works as well
        press(selector, KEY.Key_Enter)
        table = (100, 100, 700, 580)
        assert selector.results == [
            Calibration(
                Rect(100, 100, 600, 480),
                pytest.approx(fractions((250, 120, 550, 220), table)),
                pytest.approx(fractions((260, 380, 530, 530), table)),
            )
        ]

    def test_enter_accepts_the_boxes_that_are_already_there(self, select):
        selector = select(shot())
        press(selector, KEY.Key_Return, KEY.Key_Return, KEY.Key_Return)
        (got,) = selector.results
        assert 0.7 * 800 < got.region.w < 0.9 * 800 and 0.7 * 600 < got.region.h < 0.9 * 600
        assert got.zone_at(0.5, 0.15) is Zone.DEALER, "the dealer sits at the top"
        assert got.zone_at(0.5, 0.8) is Zone.PLAYER, "my cards lie in the lower middle"
        assert got.zone_at(0.05, 0.6) is Zone.OTHER and got.zone_at(0.95, 0.6) is Zone.OTHER

    def test_with_the_buttons(self, select):
        selector = select(shot())
        banner = selector.sheets[0].banner
        for _ in range(2):
            QTest.mouseClick(banner.use, LEFT_BUTTON)
        assert selector.selection.step is Step.MINE
        QTest.mouseClick(banner.back, LEFT_BUTTON)
        assert selector.selection.step is Step.DEALER
        QTest.mouseClick(banner.use, LEFT_BUTTON)
        QTest.mouseClick(banner.use, LEFT_BUTTON)
        assert isinstance(selector.results[0], Calibration)

    def test_each_step_says_what_to_do_in_one_line(self, select):
        selector = select(shot())
        for step in Step:
            shown = texts(selector.sheets[0])
            assert {*WORDS[step], f"Step {step + 1} of 3"} <= set(shown)
            assert overflow(selector.sheets[0].banner) == []
            press(selector, KEY.Key_Return)

    def test_back_keeps_what_was_drawn(self, select):
        selector = select(shot())
        sheet = selector.sheets[0]
        drag(sheet, (100, 100), (700, 580))
        press(selector, KEY.Key_Return)
        drag(sheet, (250, 120), (550, 220))
        press(selector, KEY.Key_Backspace)
        assert selector.selection.step is Step.TABLE
        assert box_of(selector) == pytest.approx((100, 100, 600, 480))
        press(selector, KEY.Key_Return)
        assert box_of(selector) == pytest.approx((250, 120, 300, 100))

    def test_back_on_the_first_step_does_nothing(self, select):
        selector = select(shot())
        press(selector, KEY.Key_Backspace)
        assert selector.selection.step is Step.TABLE and selector.results == []

    def test_holding_enter_does_not_skip_steps(self, select, qapp):
        selector = select(shot())
        press(selector, KEY.Key_Return)
        for _ in range(5):
            held = QKeyEvent(QEvent.Type.KeyPress, KEY.Key_Return, Qt.KeyboardModifier.NoModifier, "\r", True)
            qapp.sendEvent(selector.current, held)
        assert selector.selection.step is Step.DEALER


class TestBoxesFromTheCards:
    """The boxes for the dealer's cards and mine are offered where the cards are, and say what they would make of
    them."""

    def chosen(self, select, look):
        selector = select(shot(), look=look)
        drag(selector.sheets[0], TABLE[:2], TABLE[2:])
        press(selector, KEY.Key_Return)
        return selector

    def test_they_are_offered_where_the_cards_are(self, select):
        look = Look()
        selector = self.chosen(select, look)
        assert fractions(_edges(box_of(selector)), TABLE) == pytest.approx(OFFERED[0])
        press(selector, KEY.Key_Return)
        assert fractions(_edges(box_of(selector)), TABLE) == pytest.approx(OFFERED[1])
        press(selector, KEY.Key_Return)
        (got,) = selector.results
        assert (got.dealer_zone, got.player_zone) == (pytest.approx(OFFERED[0]), pytest.approx(OFFERED[1]))
        assert look.seen == [(480, 600, 3)], "only the chosen table, and only once"

    def test_what_the_boxes_read_is_said_and_follows_them(self, select):
        selector = self.chosen(select, Look())
        assert "Now read as: dealer 2 · yours 9 A" in texts(selector.sheets[0])
        press(selector, KEY.Key_Return)
        assert "Now read as: dealer 2 · yours 9 A" in texts(selector.sheets[0])
        drag(selector.sheets[0], (600, 400), (690, 560))  # my box, away from the cards
        assert "Now read as: dealer 2 · yours none · others 9 A" in texts(selector.sheets[0])
        assert overflow(selector.sheets[0].banner) == []

    def test_without_cards_the_usual_boxes_are_offered(self, select):
        plain = select(shot())
        drag(plain.sheets[0], TABLE[:2], TABLE[2:])
        press(plain, KEY.Key_Return)
        for look in (Look(cards=(), zones=None), Look(zones=None)):
            selector = self.chosen(select, look)
            assert box_of(selector) == pytest.approx(box_of(plain))
        assert any(line.startswith("Now read as:") for line in texts(selector.sheets[0])), (
            "cards, but no boxes"
        )
        selector = self.chosen(select, Look(cards=(), zones=None))
        assert set(WORDS[Step.DEALER]) <= set(texts(selector.sheets[0]))

    def test_a_box_drawn_by_hand_stays_and_a_new_table_is_looked_at_again(self, select):
        look = Look()
        selector = self.chosen(select, look)
        drag(selector.sheets[0], (250, 120), (550, 220))
        press(selector, KEY.Key_Backspace)
        press(selector, KEY.Key_Return)
        assert box_of(selector) == pytest.approx((250, 120, 300, 100))
        assert len(look.seen) == 1
        press(selector, KEY.Key_Backspace)
        drag(selector.sheets[0], (60, 60), (760, 590))
        press(selector, KEY.Key_Return, KEY.Key_Return)
        assert look.seen == [(480, 600, 3), (530, 700, 3)]

    def test_a_recogniser_that_fails_leaves_the_usual_boxes(self, select, caplog):
        def broken(picture, dealer, mine):
            raise ValueError("the model file is damaged")

        selector = self.chosen(select, broken)
        press(selector, KEY.Key_Return, KEY.Key_Return)
        assert isinstance(selector.results[0], Calibration)
        assert "damaged" in caplog.text


def _edges(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


class TestCancel:
    @pytest.mark.parametrize("steps_before", [0, 1, 2])
    def test_escape_at_any_step(self, select, steps_before):
        selector = select(shot())
        press(selector, *[KEY.Key_Return] * steps_before, KEY.Key_Escape)
        assert selector.results == [None]
        assert not selector.sheets[0].isVisible()

    def test_button(self, select):
        selector = select(shot())
        QTest.mouseClick(selector.sheets[0].banner.cancel, LEFT_BUTTON)
        assert selector.results == [None]

    def test_closing_a_window_of_the_selector(self, select):
        selector = select(shot(), shot(left=800))
        selector.sheets[1].close()
        assert selector.results == [None], "said once, although two windows close"
        assert not selector.sheets[0].isVisible()


class TestAdjust:
    @pytest.fixture
    def selector(self, select):
        selector = select(shot())
        drag(selector.sheets[0], (200, 200), (400, 300))
        return selector

    @pytest.mark.parametrize(
        ("grip", "to", "box"),
        [
            ((200, 250), (150, 260), (150, 200, 250, 100)),  # left edge
            ((400, 250), (450, 120), (200, 200, 250, 100)),  # right edge
            ((300, 200), (310, 150), (200, 150, 200, 150)),  # upper edge
            ((300, 300), (290, 350), (200, 200, 200, 150)),  # lower edge
            ((200, 200), (180, 170), (180, 170, 220, 130)),  # corners
            ((400, 200), (420, 170), (200, 170, 220, 130)),
            ((200, 300), (180, 330), (180, 200, 220, 130)),
            ((400, 300), (420, 330), (200, 200, 220, 130)),
            ((204, 250), (154, 250), (154, 200, 246, 100)),  # a little beside the edge still takes hold
            ((200, 250), (500, 250), (400, 200, 100, 100)),  # past the other edge: it turns round
        ],
    )
    def test_drag_an_edge_or_a_corner(self, selector, grip, to, box):
        drag(selector.sheets[0], grip, to)
        assert box_of(selector) == pytest.approx(box, abs=0.01)

    def test_drag_inside_or_outside_draws_a_new_box(self, selector):
        drag(selector.sheets[0], (250, 220), (350, 280))
        assert box_of(selector) == pytest.approx((250, 220, 100, 60))
        drag(selector.sheets[0], (500, 400), (600, 500))
        assert box_of(selector) == pytest.approx((500, 400, 100, 100))

    @pytest.mark.parametrize("end", [(300, 250), (302, 251), (420, 252), (310, 400)])
    def test_a_click_or_a_slip_of_the_hand_changes_nothing(self, selector, end):
        start = (300, 250) if end[1] < 300 else (308, 250)
        drag(selector.sheets[0], start, end)
        assert box_of(selector) == pytest.approx((200, 200, 200, 100))

    def test_the_other_mouse_buttons_do_nothing(self, selector):
        sheet = selector.sheets[0]
        QTest.mousePress(sheet, Qt.MouseButton.RightButton, pos=QPoint(10, 10))
        QTest.mouseMove(sheet, QPoint(500, 500))
        QTest.mouseRelease(sheet, Qt.MouseButton.RightButton, pos=QPoint(500, 500))
        assert box_of(selector) == pytest.approx((200, 200, 200, 100))

    def test_never_outside_the_monitor(self, selector):
        drag(selector.sheets[0], (300, 250), (-300, 5000))
        assert box_of(selector) == pytest.approx((0, 250, 300, 350))

    def test_nudge(self, selector):
        press(selector, KEY.Key_Left, KEY.Key_Left, KEY.Key_Up)
        assert box_of(selector) == pytest.approx((198, 199, 200, 100))
        press(selector, KEY.Key_Right, KEY.Key_Down, modifier=CTRL)
        assert box_of(selector) == pytest.approx((208, 209, 200, 100))
        press(selector, KEY.Key_Right, KEY.Key_Up, modifier=SHIFT)
        assert box_of(selector) == pytest.approx((208, 209, 201, 99))

    def test_nudging_stops_at_the_border_and_keeps_the_size(self, selector):
        press(selector, *[KEY.Key_Left] * 30, *[KEY.Key_Down] * 40, modifier=CTRL)
        assert box_of(selector) == pytest.approx((0, 500, 200, 100))
        press(selector, *[KEY.Key_Down] * 3, modifier=CTRL | SHIFT)
        assert box_of(selector) == pytest.approx((0, 500, 200, 100))
        press(selector, *[KEY.Key_Up] * 30, modifier=CTRL | SHIFT)
        assert box_of(selector)[3] >= 24, "it cannot shrink to nothing"

    def test_the_cards_must_lie_on_the_table(self, selector):
        press(selector, KEY.Key_Return)
        drag(selector.sheets[0], (100, 100), (300, 260))
        assert box_of(selector) == pytest.approx((200, 200, 100, 60))
        press(selector, KEY.Key_Return)
        drag(selector.sheets[0], (300, 240), (700, 590))
        press(selector, KEY.Key_Return)
        (got,) = selector.results
        assert got.dealer_zone == pytest.approx((0, 0, 0.5, 0.6))
        assert got.player_zone == pytest.approx((0.5, 0.4, 1, 1))

    def test_a_smaller_table_takes_the_boxes_on_it_along(self, selector):
        press(selector, KEY.Key_Return)
        drag(selector.sheets[0], (220, 210), (390, 250))
        press(selector, KEY.Key_Backspace)
        drag(selector.sheets[0], (260, 230), (500, 330))
        press(selector, KEY.Key_Return)
        assert box_of(selector) == pytest.approx((260, 230, 130, 20))


class TestCoordinates:
    """The result is in the units of ``mss``, whatever the picture and the window are measured in."""

    def table_at(self, selector, start, end):
        drag(selector.current, start, end)
        press(selector, KEY.Key_Return, KEY.Key_Return, KEY.Key_Return)
        return selector.results[0].region

    def test_a_picture_twice_as_large_as_the_monitor(self, select):
        """macOS: the monitor counts 720 x 450 points, the picture has 1440 x 900 pixels."""
        selector = select(shot(width=720, height=450, scale=2))
        assert selector.selection.shots[0].image.width() == 1440
        assert self.table_at(selector, (100, 80), (600, 400)) == Rect(100, 80, 500, 320)

    def test_a_window_half_as_large_as_the_monitor(self, select):
        """Windows and Linux at 200%: the monitor has 1600 x 1200 pixels, Qt sees 800 x 600."""
        selector = select(shot(width=1600, height=1200))
        selector.sheets[0].resize(800, 600)
        assert self.table_at(selector, (100, 100), (600, 400)) == Rect(200, 200, 1000, 600)

    def test_both_at_once(self, select):
        selector = select(shot(left=-900, top=40, width=900, height=600, scale=2))
        selector.sheets[0].resize(600, 400)
        assert self.table_at(selector, (100, 80), (500, 300)) == Rect(-900 + 150, 40 + 120, 600, 330)

    def test_an_odd_scale_never_leaves_the_monitor(self, select):
        selector = select(shot(left=100, top=50, width=1367, height=769))
        selector.sheets[0].resize(1093, 615)  # 125%
        got = self.table_at(selector, (1, 1), (5000, 5000))
        assert got.x >= 100 and got.y >= 50
        assert got.right <= 100 + 1367 and got.bottom <= 50 + 769
        assert got.right >= 100 + 1366 and got.bottom >= 50 + 768

    def test_zones_do_not_depend_on_the_scale(self, select):
        results = []
        for scale in (1, 2):
            selector = select(shot(width=700, height=500, scale=scale))
            sheet = selector.sheets[0]
            drag(sheet, (50, 60), (650, 460))
            press(selector, KEY.Key_Return)
            drag(sheet, (200, 70), (500, 170))
            press(selector, KEY.Key_Return)
            drag(sheet, (200, 300), (500, 450))
            press(selector, KEY.Key_Return)
            results.append(selector.results[0])
        assert results[0].region == results[1].region
        assert results[0].dealer_zone == pytest.approx(results[1].dealer_zone)
        assert results[0].player_zone == pytest.approx(results[1].player_zone)


class TestSeveralMonitors:
    def test_the_table_can_be_on_any_of_them(self, select):
        selector = select(shot(), shot(left=800, top=-100, width=640, height=480))
        assert selector.sheets[0].is_current and not selector.sheets[1].is_current
        assert "Is the table on this screen?" in texts(selector.sheets[1])
        drag(selector.sheets[1], (100, 100), (500, 400))
        assert selector.sheets[1].is_current and not selector.sheets[0].is_current
        press(selector, KEY.Key_Return)
        assert "Go on where the table is" in texts(selector.sheets[0])
        press(selector, KEY.Key_Return, KEY.Key_Return)
        assert selector.results[0].region == Rect(900, 0, 400, 300)

    def test_only_the_table_may_move_to_another_monitor(self, select):
        selector = select(shot(), shot(left=800))
        press(selector, KEY.Key_Return)
        drag(selector.sheets[1], (100, 100), (500, 400))
        assert selector.sheets[0].is_current

    def test_keys_work_whichever_window_has_the_keyboard(self, select):
        selector = select(shot(), shot(left=800))
        before = box_of(selector)
        QTest.keyClick(selector.sheets[1], KEY.Key_Right)
        assert box_of(selector)[0] == before[0] + 1
        QTest.keyClick(selector.sheets[1], KEY.Key_Escape)
        assert selector.results == [None]

    def test_it_can_begin_on_the_second(self, select):
        assert select(shot(), shot(left=800), start_on=1).sheets[1].is_current

    @pytest.mark.parametrize(("left", "top", "expected"), [(0, 0, 0), (1920, 0, 1), (-1280, 200, 2)])
    def test_windows_go_to_the_right_screen(self, left, top, expected):
        """Qt at 200% says the second screen begins at 1920 but is only 960 wide."""
        corners = [QRect(0, 0, 1920, 1080), QRect(1920, 0, 960, 540), QRect(-1280, 200, 1280, 720)]
        screens = [SimpleNamespace(geometry=lambda corner=corner: corner) for corner in corners]
        monitor = MonitorShot(left, top, 1920, 1080, QImage())
        assert region._screen_of(monitor, screens) is screens[expected]


class TestLooks:
    @pytest.mark.parametrize("size", [(1280, 800), (800, 600), (640, 400)])
    def test_everything_can_be_read_at_every_step(self, select, size, qtlog):
        selector = select(shot(width=size[0], height=size[1]), shot(left=5000, width=500, height=300))
        for _ in Step:
            for sheet in selector.sheets:
                assert overflow(sheet) == []
                assert hard_to_read(sheet) == []
                assert unnamed(sheet) == []
            press(selector, KEY.Key_Return)
        assert [r.message for r in qtlog.records] == []

    def test_the_banner_keeps_away_from_the_box(self, select):
        selector = select(shot(width=1280, height=800))
        sheet = selector.sheets[0]
        for box in ((100, 150, 1200, 780), (100, 20, 1200, 650), (20, 200, 640, 780)):
            drag(sheet, box[:2], box[2:])
            assert not sheet.banner.geometry().intersects(QRect(QPoint(*box[:2]), QPoint(*box[2:])))

    def test_the_banner_is_out_of_the_way_while_dragging(self, select):
        selector = select(shot())
        sheet = selector.sheets[0]
        QTest.mousePress(sheet, LEFT_BUTTON, pos=QPoint(100, 300))
        QTest.mouseMove(sheet, QPoint(300, 500))
        assert not sheet.rect().intersects(sheet.banner.geometry())
        QTest.mouseRelease(sheet, LEFT_BUTTON, pos=QPoint(300, 500))
        assert sheet.rect().contains(sheet.banner.geometry())

    def test_a_box_can_begin_under_the_banner(self, select):
        """The corner of the table may well be behind the instructions, above all on a small screen."""
        selector = select(shot())
        sheet, banner = selector.sheets[0], selector.sheets[0].banner
        grabbed = banner.title.geometry().center()
        start = banner.mapTo(sheet, grabbed)
        QTest.mousePress(banner, LEFT_BUTTON, pos=grabbed)
        QTest.mouseMove(banner, banner.mapFrom(sheet, QPoint(500, 300)))
        QTest.mouseMove(banner, banner.mapFrom(sheet, QPoint(780, 590)))
        QTest.mouseRelease(banner, LEFT_BUTTON, pos=banner.mapFrom(sheet, QPoint(780, 590)))
        assert box_of(selector) == (start.x(), start.y(), 780 - start.x(), 590 - start.y())

    def test_the_chosen_part_is_bright_and_the_rest_is_dimmed(self, select):
        selector = select(shot())
        sheet = selector.sheets[0]
        drag(sheet, (100, 300), (400, 500))
        shown, original = sheet.grab().toImage(), selector.selection.shots[0].image
        assert shown.pixelColor(150, 350) == original.pixelColor(150, 350)
        assert shown.pixelColor(600, 550).lightness() < 0.75 * original.pixelColor(600, 550).lightness()

    @pytest.mark.parametrize(
        ("spot", "shape"),
        [
            ((200, 300), "SizeHorCursor"),
            ((300, 250), "SizeVerCursor"),
            ((200, 250), "SizeFDiagCursor"),
            ((400, 250), "SizeBDiagCursor"),
            ((300, 300), "CrossCursor"),
            ((600, 500), "CrossCursor"),
        ],
    )
    def test_the_pointer_shows_what_a_drag_will_do(self, select, qtbot, spot, shape):
        selector = select(shot())
        sheet = selector.sheets[0]
        drag(sheet, (200, 250), (400, 350))
        sheet.setCursor(Qt.CursorShape.WaitCursor)
        QTest.mouseMove(sheet, QPoint(*spot))
        qtbot.waitUntil(lambda: sheet.cursor().shape().name == shape)


class TestCalibrate:
    """The whole call, with the screen shots made up."""

    @pytest.fixture
    def seen(self, monkeypatch):
        """What was visible at the moment the picture was taken."""
        seen = []

        def shots():
            seen.append([w for w in QApplication.topLevelWidgets() if w.isVisible()])
            return [shot()]

        monkeypatch.setattr(region, "take_shots", shots)
        return seen

    def later(self, *keys):
        """Press ``keys`` in the selector once it is open."""

        def go():
            sheets = [
                w for w in QApplication.topLevelWidgets() if isinstance(w, region._Sheet) and w.isVisible()
            ]
            if not sheets:
                QTimer.singleShot(20, go)
                return
            for key in keys:
                QTest.keyClick(sheets[0], key)

        QTimer.singleShot(0, go)

    def test_returns_the_choice(self, seen):
        self.later(KEY.Key_Return, KEY.Key_Return, KEY.Key_Return)
        got = calibrate()
        assert isinstance(got, Calibration) and got.region.w > 100

    def test_returns_none_when_cancelled(self, seen):
        self.later(KEY.Key_Escape)
        assert calibrate() is None

    def test_the_boxes_come_from_what_it_is_given_to_look_with(self, seen):
        look = Look(zones=((0.0, 0.0, 1.0, 0.3), (0.0, 0.3, 1.0, 1.0)))
        self.later(KEY.Key_Return, KEY.Key_Return, KEY.Key_Return)
        got = calibrate(look=look)
        assert got.dealer_zone == pytest.approx((0.0, 0.0, 1.0, 0.3), abs=0.002) and len(look.seen) == 1

    def test_our_own_windows_are_not_in_the_picture_and_come_back(self, seen, shown):
        panel, pad = shown(SidePanel()), shown(ManualPad())
        got = []
        panel.command.connect(got.append)
        pad.hide()
        self.later(KEY.Key_Escape)
        calibrate(panel)
        assert seen == [[]]
        assert panel.isVisible() and not pad.isVisible(), "each as it was before"
        assert got == [], "putting the panel away does not mean quitting"

    def test_a_refusal_is_explained(self, monkeypatch, shown):
        said = []
        monkeypatch.setattr(QMessageBox, "exec", lambda box: said.append((box.text(), box.informativeText())))

        def refuse():
            raise RuntimeError("XOpenDisplay() failed")

        monkeypatch.setattr(region, "take_shots", refuse)
        panel = shown(SidePanel())
        assert calibrate(panel) is None
        assert panel.isVisible()
        ((what, why),) = said
        assert "cannot be captured" in what
        assert "XOpenDisplay() failed" in why and "Entering cards by hand works" in why


class TestTakeShots:
    @pytest.fixture
    def screen(self, monkeypatch):
        """A stand-in for ``mss`` with two monitors, the second one being the main one."""
        monitors = [
            {"left": -300, "top": 0, "width": 500, "height": 100},
            {"left": -300, "top": 0, "width": 300, "height": 100},
            {"left": 0, "top": 0, "width": 200, "height": 100, "is_primary": True},
        ]

        class Screen:
            colour = (10, 20, 200, 255)  # BGRA
            primary_monitor = monitors[2]

            def __init__(self):
                self.monitors = monitors

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def grab(self, monitor):
                wide, high = 2 * monitor["width"], 2 * monitor["height"]  # a picture finer than the units
                half = bytes(self.colour) * (wide * high // 2)
                return SimpleNamespace(bgra=bytes(4) * (wide * high // 2) + half, width=wide, height=high)

        monkeypatch.setattr(region.mss, "MSS", Screen)
        return Screen

    def test_every_monitor_with_the_main_one_first(self, screen):
        shots = take_shots()
        assert [(s.left, s.top, s.width, s.height) for s in shots] == [(0, 0, 200, 100), (-300, 0, 300, 100)]
        assert (shots[0].image.width(), shots[0].image.height()) == (400, 200)
        assert shots[0].image.pixelColor(5, 195) == QColor(200, 20, 10)

    def test_an_empty_picture_counts_as_a_refusal(self, screen):
        screen.colour = (0, 0, 0, 0)
        with pytest.raises(RuntimeError, match="empty"):
            take_shots()

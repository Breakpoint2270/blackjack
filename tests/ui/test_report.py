"""The report window: everything it says fits and can be read, and its chart shows what the numbers say."""

import time
from dataclasses import replace
from itertools import combinations

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.interfaces import PlayedRound
from blackjack_coach.reckoning import reckon
from blackjack_coach.ui import report_words as words
from blackjack_coach.ui import theme
from blackjack_coach.ui.report import ReportWindow
from blackjack_coach.ui.samples import report_samples
from blackjack_coach.ui.wording import MINUS

from .inspection import hard_to_read, key, overflow, texts, unnamed, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton
SAMPLES = report_samples()


@pytest.fixture
def window(shown):
    return shown(ReportWindow())


def rows(window) -> list[tuple[str, ...]]:
    """What the table shows, as it is shown."""
    model = window.table.model()
    return [
        tuple(model.index(row, column).data() for column in range(model.columnCount()))
        for row in range(model.rowCount())
    ]


class TestEveryState:
    @pytest.fixture(params=[(name, whole) for name in SAMPLES for whole in (False, True)], ids=str)
    def rendered(self, request, window, qapp, qtlog):
        name, whole = request.param
        state = SAMPLES[name]
        window.render(state)
        if whole:
            QTest.mouseClick(window.all, LEFT_BUTTON)
        qapp.processEvents()
        window.report = state.everything if whole else state.session
        window.state = state
        yield window
        assert [r.message for r in qtlog.records] == []

    def test_says_what_there_is_to_say(self, rendered):
        shown, report = texts(rendered), rendered.report
        wanted = [
            words.result(report),
            words.extent(report),
            words.verdict(report),
            words.small_print(report),
        ]
        wanted += [text for part in words.parts(report, judged=rendered.state.judged) for text in part]
        wanted += [words.outlook(report)] if words.outlook(report) else []
        assert [text for text in wanted if text not in shown] == []

    def test_nothing_is_cut_or_overlaps(self, rendered):
        assert overflow(rendered) == []

    def test_everything_is_readable(self, rendered):
        assert hard_to_read(rendered) == []

    def test_every_control_has_a_name_and_can_be_reached_with_the_arrow_keys(self, rendered):
        assert unnamed(rendered) == []
        wanted = {*visible(rendered, QAbstractButton), *([rendered.chart] if rendered.report.counted else [])}
        reached = set()
        rendered.setFocus()
        for _ in range(3 * len(wanted)):
            QTest.keyClick(rendered.focusWidget(), Qt.Key.Key_Down)
            reached.add(rendered.focusWidget())
        assert reached >= wanted

    def test_the_window_keeps_its_size(self, rendered):
        assert (rendered.width(), rendered.height()) == (460, 520)

    def test_the_table_has_every_round_or_every_session(self, rendered):
        QTest.mouseClick(rendered.as_table, LEFT_BUTTON)
        state = rendered.state
        if rendered.all.isChecked():
            assert rows(rendered) == words.session_rows([*state.earlier, (state.started, state.session)])
        else:
            assert rows(rendered) == words.round_rows(state.session)
        assert overflow(rendered) == []


class TestWhatIsShown:
    def test_this_session_at_first_and_all_of_them_on_request(self, window):
        window.render(SAMPLES["normal"])
        assert window.this.isChecked() and not window.all.isChecked()
        assert words.extent(SAMPLES["normal"].session) in texts(window)
        QTest.mouseClick(window.all, LEFT_BUTTON)
        assert window.all.isChecked() and not window.this.isChecked()
        assert words.extent(SAMPLES["normal"].everything) in texts(window)
        QTest.mouseClick(window.this, LEFT_BUTTON)
        assert words.extent(SAMPLES["normal"].session) in texts(window)

    def test_the_choice_outlasts_the_next_round(self, window):
        window.render(SAMPLES["normal"])
        QTest.mouseClick(window.all, LEFT_BUTTON)
        QTest.mouseClick(window.as_table, LEFT_BUTTON)
        window.render(SAMPLES["long"])
        assert words.extent(SAMPLES["long"].everything) in texts(window)
        assert window.table.isVisible() and not window.chart.isVisible()

    def test_the_table_takes_the_place_of_the_chart_and_gives_it_back(self, window):
        window.render(SAMPLES["normal"])
        assert window.chart.isVisible() and not window.table.isVisible()
        QTest.mouseClick(key(window, "Show every round as a table"), LEFT_BUTTON)
        assert window.table.isVisible() and not window.chart.isVisible()
        QTest.mouseClick(key(window, "Show the chart"), LEFT_BUTTON)
        assert window.chart.isVisible() and not window.table.isVisible()

    def test_without_a_round_there_is_no_chart_to_look_at(self, window):
        window.render(SAMPLES["empty"])
        assert not window.chart.isVisible()
        window.render(SAMPLES["first-round"])
        assert window.chart.isVisible()

    def test_the_first_row_of_the_table_is_the_newest_round(self, window):
        window.render(SAMPLES["normal"])
        QTest.mouseClick(window.as_table, LEFT_BUTTON)
        assert rows(window)[0][0] == str(SAMPLES["normal"].session.counted)
        assert window.table.horizontalHeader().count() == len(words.ROUND_COLUMNS)


class TestTheChart:
    @pytest.fixture
    def chart(self, window, qapp):
        window.render(SAMPLES["normal"])
        qapp.processEvents()
        return window.chart

    def ink(self, chart, spot: QPointF):
        """What is painted there."""
        return chart.grab().toImage().pixelColor(spot.toPoint())

    def test_the_line_ends_at_the_result(self, chart):
        report = SAMPLES["normal"].session
        assert self.ink(chart, chart.spot(report.counted, report.result)) == theme.color(theme.CHALK)

    def test_it_begins_at_nothing(self, chart):
        report = SAMPLES["normal"].session
        start, end = chart.spot(0, 0.0), chart.spot(report.counted, 0.0)
        assert start.x() < 60 and end.x() > chart.width() - 70
        assert start.y() == end.y()

    def test_normal_luck_is_shaded_as_far_as_it_reaches(self, chart):
        report = SAMPLES["normal"].session
        n = report.counted * 3 // 4
        point = report.curve[n - 1]
        reach = report.NORMAL * point.spread
        bare = self.ink(chart, chart.spot(n, point.expected + reach) - QPointF(0.0, 5.0))
        for way in (-1, 1):
            edge = chart.spot(n, point.expected + way * reach)
            inside, outside = edge + QPointF(0.0, way * 4.0), edge - QPointF(0.0, way * 4.0)
            assert self.ink(chart, inside) != self.ink(chart, outside), way
        assert bare == theme.color(theme.RAIL)

    def test_all_of_it_lies_inside(self, chart, window):
        for state in SAMPLES.values():
            window.render(state)
            for report in (state.session, state.everything):
                chart.show_report(report)
                for n, point in enumerate(report.curve, start=1):
                    reach = report.NORMAL * point.spread
                    for amount in (point.result, point.expected - reach, point.expected + reach):
                        assert chart.plot.adjusted(-1, -1, 1, 1).contains(chart.spot(n, amount))

    def test_what_is_written_around_the_lines_is_not_cut(self, chart):
        rich = reckon([PlayedRound(1, n, 1e5, 1e5, 0.0, 1.3) for n in range(1, 31)])
        reports = [report for state in SAMPLES.values() for report in (state.session, state.everything)]
        for report in filter(lambda r: r.counted, [*reports, rich]):
            chart.show_report(report)
            for reads, head in ((False, words.LEGEND), (True, [words.reading(report, report.counted)])):
                chart.setFocus() if reads else chart.clearFocus()
                written = chart.written()
                assert {*head, words.ending(report)} <= {text for text, _ in written}
                for text, box in written:
                    assert QRectF(chart.rect()).adjusted(2, 0, -2, 0).contains(box), text
                for (one, a), (two, b) in combinations(written, 2):
                    assert not a.intersects(b), (one, two)

    def test_pointing_at_it_reads_the_nearest_round(self, chart):
        report = SAMPLES["normal"].session
        spot = chart.spot(20, 0.0)
        QTest.mouseMove(chart, (spot + QPointF(1.0, 30.0)).toPoint())
        assert chart.caption() == words.reading(report, 20)
        QTest.mouseMove(chart, QPoint(chart.width() - 2, 100))
        assert chart.caption() == words.reading(report, report.counted)

    def test_when_the_pointer_leaves_the_legend_is_back(self, chart, qapp):
        QTest.mouseMove(chart, chart.spot(20, 0.0).toPoint())
        assert chart.caption()
        qapp.sendEvent(chart, QEvent(QEvent.Type.Leave))
        assert chart.caption() == ""

    def test_the_arrow_keys_read_it_too(self, chart):
        report = SAMPLES["normal"].session
        chart.setFocus()
        assert chart.caption() == words.reading(report, report.counted)
        QTest.keyClick(chart, Qt.Key.Key_Left)
        assert chart.caption() == words.reading(report, report.counted - 1)
        QTest.keyClick(chart, Qt.Key.Key_Home)
        assert chart.caption() == words.reading(report, 1)
        QTest.keyClick(chart, Qt.Key.Key_Left)
        assert chart.caption() == words.reading(report, 1)
        QTest.keyClick(chart, Qt.Key.Key_Right)
        assert chart.caption() == words.reading(report, 2)
        QTest.keyClick(chart, Qt.Key.Key_End)
        assert chart.caption() == words.reading(report, report.counted)
        assert words.reading(report, report.counted) in chart.accessibleDescription()
        QTest.keyClick(chart, Qt.Key.Key_Down)
        assert not chart.hasFocus()

    def test_a_new_round_moves_on_what_the_keys_read_only_if_it_was_the_newest(self, chart, window):
        state = SAMPLES["normal"]
        longer = replace(
            state,
            session=reckon([PlayedRound(9, 9, 10.0, 10.0, 0.0, 1.3)], state.session),
            everything=state.everything,
        )
        chart.setFocus()
        window.render(longer)
        assert chart.caption().startswith(f"Round {state.session.counted + 1}:")
        QTest.keyClick(chart, Qt.Key.Key_Home)
        window.render(state)
        assert chart.caption().startswith("Round 1:")


class TestTheWindow:
    def test_closes_with_its_key_and_the_keyboard(self, window, qtbot):
        for close in (
            lambda: QTest.mouseClick(key(window, "Close (Ctrl+W)"), LEFT_BUTTON),
            lambda: QTest.keyClick(window, Qt.Key.Key_Escape),
            lambda: QTest.keyClick(window, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier),
        ):
            window.show()
            qtbot.waitUntil(window.isActiveWindow)
            close()
            qtbot.waitUntil(lambda: not window.isVisible())

    def test_dragging_works_on_the_chart_too(self, window):
        window.render(SAMPLES["normal"])
        window.move(200, 20)
        QTest.mousePress(window.chart, LEFT_BUTTON, pos=QPoint(100, 100))
        QTest.mouseMove(window.chart, QPoint(130, 120))
        QTest.mouseRelease(window.chart, LEFT_BUTTON, pos=QPoint(130, 120))
        assert window.pos() != QPoint(200, 20)

    def test_twenty_thousand_rounds_are_drawn_without_a_hitch(self, window, qapp):
        state = SAMPLES["long"]
        assert state.everything.counted > 20_000
        window.render(state)
        QTest.mouseClick(window.all, LEFT_BUTTON)
        began = time.perf_counter()
        for _ in range(5):
            window.render(replace(state, started=state.started + 1))
            window.repaint()
        assert (time.perf_counter() - began) / 5 < 0.1

    def test_amounts_use_the_same_minus_everywhere(self, window):
        for state in SAMPLES.values():
            window.render(state)
            assert not [text for text in texts(window) if "-" in text.replace(MINUS, "")]

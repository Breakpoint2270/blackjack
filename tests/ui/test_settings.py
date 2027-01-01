"""The settings dialog: everything a user would change, and no way to save nonsense."""

import dataclasses
import sys
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit, QScrollArea

from blackjack_coach.config import (
    AppConfig,
    LearningConfig,
    UiConfig,
    VisionConfig,
    for_blackjacktrainer,
)
from blackjack_coach.interfaces import (
    BettingConfig,
    Calibration,
    DoubleRule,
    Mode,
    Rect,
    Rules,
    SurrenderRule,
)
from blackjack_coach.ui.settings import TABS, SettingsDialog, hotkey_note, parse_number

LEFT_BUTTON = Qt.MouseButton.LeftButton

#: Nothing here is a default or a round number.
UNUSUAL = AppConfig(
    rules=Rules(
        decks=3, hit_soft_17=True, blackjack_payout=1.35, double_after_split=True, surrender=SurrenderRule.LATE,
        penetration=1 / 3, max_split_hands=4, resplit_aces=True, hit_split_aces=True, dealer_peeks=False,
        double_rule=DoubleRule.TEN_ELEVEN,
    ),
    betting=BettingConfig(1234.5, 2.5, 77.7, 0.5, 1 / 7, 0.0123456, can_sit_out=False),
    vision=VisionConfig(Calibration(Rect(-5, 6, 700, 800), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), 12.5, 0.876, 7),
    ui=UiConfig(Mode.SCREEN, (10, 20), (30, 40), 0.55, auto_target=False, global_hotkeys=True),
    learning=LearningConfig(False, False),
)  # fmt: skip


@pytest.fixture
def dialog(shown):
    return lambda config=None: shown(SettingsDialog(config or AppConfig()))


def enter(dialog, key, text):
    """Replace the text of a field the way a user does it, and leave the field."""
    editor = dialog.rows[key].editor
    show(dialog, key)
    editor.setFocus()
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    QTest.keyClicks(editor, text)
    dialog.save.setFocus()


def show(dialog, key):
    dialog.tabs.setCurrentIndex(
        next(n for n, (_, fields) in enumerate(TABS) if key in [f.key for f in fields])
    )


def message(dialog, key):
    label = dialog.rows[key].message
    return "" if label.isHidden() else label.text()


def save(dialog):
    QTest.mouseClick(dialog.save, LEFT_BUTTON)
    return None if dialog.isVisible() else dialog.result_config()


class TestRoundTrip:
    @pytest.mark.parametrize("config", [AppConfig(), UNUSUAL], ids=["defaults", "unusual"])
    def test_saving_without_a_change_changes_nothing(self, dialog, config):
        assert save(dialog(config)) == config

    def test_every_setting_is_here_or_left_out_on_purpose(self, dialog):
        """Whoever adds a setting must decide whether the user gets to see it."""
        there = {
            f"{section.name}.{field.name}"
            for section in dataclasses.fields(AppConfig)
            for field in dataclasses.fields(section.default_factory)
        }
        assert there - set(dialog().rows) == {
            "vision.calibration",  # chosen on the screen
            "ui.panel_pos", "ui.pad_pos", "ui.compact_pos",  # where they are dragged to
            "ui.compact", "ui.voice",  # in the menu of the panel
        }  # fmt: skip

    @pytest.mark.parametrize(
        ("key", "text", "value"),
        [
            ("rules.penetration", "75", 0.75),
            ("betting.bankroll", "2,500", 2500.0),
            ("betting.min_bet", "0.5", 0.5),
            ("betting.max_bet", "1000", 1000.0),
            ("betting.bet_step", "2,5", 2.5),
            ("betting.kelly_fraction", "25%", 0.25),
            ("betting.max_bankroll_fraction", "1.5", 0.015),
            ("vision.fps", "30", 30.0),
            ("vision.ask_below", "95", 0.95),
            ("vision.confirm_frames", "5", 5),
            ("ui.opacity", "80", 0.8),
        ],
    )
    def test_numbers(self, dialog, key, text, value):
        section, name = key.split(".")
        config = AppConfig()
        window = dialog(config)
        enter(window, key, text)
        got = save(window)
        assert got == replace(config, **{section: replace(getattr(config, section), **{name: value})})
        assert type(getattr(getattr(got, section), name)) is type(value)

    @pytest.mark.parametrize("start", [AppConfig(), UNUSUAL], ids=["defaults", "unusual"])
    def test_every_choice_and_every_switch(self, dialog, start):
        for key, row in dialog(start).rows.items():
            section, name = key.split(".")
            before = getattr(getattr(start, section), name)
            if isinstance(row.editor, QCheckBox):
                window = dialog(start)
                show(window, key)
                QTest.mouseClick(window.rows[key].editor, LEFT_BUTTON)
                assert getattr(getattr(save(window), section), name) is (not before)
            elif isinstance(row.editor, QComboBox):
                values = []
                for n in range(row.editor.count()):
                    window = dialog(start)
                    window.rows[key].editor.setCurrentIndex(n)
                    values.append(getattr(getattr(save(window), section), name))
                assert before in values and len(set(values)) == row.editor.count()

    def test_what_is_not_shown_is_carried_over(self, dialog):
        window = dialog(UNUSUAL)
        enter(window, "ui.opacity", "90")
        got = save(window)
        assert got.vision.calibration == UNUSUAL.vision.calibration
        assert (got.ui.panel_pos, got.ui.pad_pos, got.ui.opacity) == ((10, 20), (30, 40), 0.9)

    def test_the_original_is_not_touched(self, dialog):
        config = AppConfig()
        window = dialog(config)
        enter(window, "betting.bankroll", "5")
        assert config == AppConfig()


class TestRefusedValues:
    @pytest.mark.parametrize(
        ("key", "text", "said"),
        [
            ("rules.penetration", "5", "Penetration must be between 10% and 100%."),
            ("betting.bankroll", "-1", "Bankroll cannot be negative."),
            ("betting.bankroll", "lots", "Enter a number."),
            ("betting.bankroll", "", "This cannot be empty."),
            ("betting.bankroll", "nan", "Enter a number."),
            ("betting.min_bet", "0", "Bet limits must satisfy 0 < min bet <= max bet."),
            ("betting.min_bet", "600", "Bet limits must satisfy 0 < min bet <= max bet."),
            ("betting.max_bet", "5", "Bet limits must satisfy 0 < min bet <= max bet."),
            ("betting.bet_step", "0", "Bet step must be positive."),
            ("betting.kelly_fraction", "150", "Kelly fraction must be above 0% and at most 100%."),
            ("betting.max_bankroll_fraction", "0", "Bankroll cap must be above 0% and at most 100%."),
            ("vision.fps", "500", "Frames per second must be between 1 and 60."),
            ("vision.ask_below", "20", "The ask-below threshold must be between 50% and 100%."),
            ("vision.confirm_frames", "2.5", "Enter a whole number."),
            ("vision.confirm_frames", "99", "Confirm frames must be between 1 and 30."),
            ("ui.opacity", "10", "Opacity must be between 30% and 100%."),
        ],
    )
    def test_the_reason_stands_next_to_the_field_until_it_is_mended(self, dialog, key, text, said):
        window = dialog()
        enter(window, key, text)
        assert message(window, key) == said
        assert window.rows[key].editor.accessibleDescription() == said
        assert [k for k in window.rows if message(window, k)] == [key], "only the field that is wrong"

        window.tabs.setCurrentIndex((window.tabs.currentIndex() + 1) % len(TABS))
        assert save(window) is None and window.isVisible(), "nothing is saved"
        assert window.rows[key].editor.isVisible(), "Save goes to the tab with the problem"
        assert window.focusWidget() is window.rows[key].editor
        assert "(1)" in window.tabs.tabText(window.tabs.currentIndex())

        QTest.keyClicks(window.rows[key].editor, window.rows[key]._shown)  # the text is selected already
        assert message(window, key) == ""
        assert save(window) == AppConfig()

    @pytest.mark.parametrize("order", [("min_bet", "max_bet"), ("max_bet", "min_bet")])
    def test_values_that_only_fit_together(self, dialog, order):
        """A minimum of 600 is impossible until the maximum goes up. The order of typing is no reason."""
        window = dialog()
        for name in order:
            enter(window, f"betting.{name}", {"min_bet": "600", "max_bet": "1000"}[name])
        assert not any(message(window, key) for key in window.rows)
        got = save(window).betting
        assert (got.min_bet, got.max_bet) == (600, 1000)

    def test_several_at_once(self, dialog):
        window = dialog()
        enter(window, "betting.bankroll", "x")
        enter(window, "betting.bet_step", "-5")
        enter(window, "vision.fps", "0")
        assert save(window) is None
        assert [k for k in window.rows if message(window, k)] == [
            "betting.bankroll", "betting.bet_step", "vision.fps",
        ]  # fmt: skip
        assert [window.tabs.tabText(n) for n in range(len(TABS))] == [
            "Table rules",
            "Money (2)",
            "Screen (1)",
            "App",
        ]
        assert window.focusWidget() is window.rows["betting.bankroll"].editor

    def test_a_wrong_number_does_not_nag_while_it_is_being_typed(self, dialog):
        window = dialog()
        editor = window.rows["vision.ask_below"].editor
        show(window, "vision.ask_below")
        editor.setFocus()
        editor.selectAll()
        QTest.keyClicks(editor, "9")  # on the way to 95
        assert message(window, "vision.ask_below") == ""


class TestNumbersAsPeopleTypeThem:
    @pytest.mark.parametrize(
        ("text", "value"),
        [
            ("1500", 1500), ("1,500", 1500), ("1 500", 1500), ("1'500", 1500), ("1.5", 1.5), ("1,5", 1.5),
            ("1,234,567.8", 1234567.8), ("1.234.567,8", 1234567.8), ("0,125", 0.125), (".5", 0.5), ("50 %", 50),
            (" 7 ", 7), ("+3", 3), ("-3", -3), ("1\N{NO-BREAK SPACE}500", 1500), ("10,00", 10), ("٣", 3),
        ],
    )  # fmt: skip
    def test_understood(self, text, value):
        assert parse_number(text) == pytest.approx(value)

    @pytest.mark.parametrize("text", ["", " ", "ten", "1e3", "inf", "nan", "1.2.3", "--1", "0x10", "1,2,3"])
    def test_refused(self, text):
        with pytest.raises(ValueError, match=r"^(Enter a number|This cannot be empty)\.$"):
            parse_number(text)

    def test_shown_the_way_it_was_understood(self, dialog):
        window = dialog()
        enter(window, "betting.bankroll", "25000")
        assert window.rows["betting.bankroll"].editor.text() == "25,000"


class TestLeaving:
    def test_result_config_opens_the_dialog_by_itself(self, qtbot):
        """The way the app uses it: ``SettingsDialog(config, panel).result_config()``."""
        window = SettingsDialog(AppConfig())
        qtbot.addWidget(window)

        def change_and_save():
            enter(window, "betting.bankroll", "777")
            QTest.mouseClick(window.save, LEFT_BUTTON)

        QTimer.singleShot(0, change_and_save)
        assert window.result_config().betting.bankroll == 777
        assert window.result_config().betting.bankroll == 777, "asking again does not open it again"

    @pytest.mark.parametrize("how", ["button", "escape", "close"])
    def test_cancel(self, dialog, how):
        window = dialog()
        enter(window, "betting.bankroll", "777")
        if how == "button":
            QTest.mouseClick(window.cancel, LEFT_BUTTON)
        elif how == "escape":
            QTest.keyClick(window, Qt.Key.Key_Escape)
        else:
            window.close()
        assert not window.isVisible() and window.result_config() is None

    def test_enter_saves(self, dialog):
        window = dialog()
        editor = window.rows["betting.bankroll"].editor
        show(window, "betting.bankroll")
        editor.setFocus()
        editor.selectAll()
        QTest.keyClicks(editor, "777")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        assert not window.isVisible() and window.result_config().betting.bankroll == 777


class TestLooks:
    def test_stays_above_the_panel(self, dialog):
        assert dialog().windowFlags() & Qt.WindowType.WindowStaysOnTopHint

    def test_everything_fits_and_has_a_name(self, dialog, qapp):
        window = dialog(UNUSUAL)
        for n in range(len(TABS)):
            window.tabs.setCurrentIndex(n)
            qapp.processEvents()
            area = window.tabs.widget(n)
            assert isinstance(area, QScrollArea)
            assert area.horizontalScrollBar().maximum() == 0 and area.verticalScrollBar().maximum() == 0
            for label in area.findChildren(QLabel):
                if label.isVisible() and not label.wordWrap():
                    assert label.width() >= label.sizeHint().width(), label.text()
        for key, row in window.rows.items():
            assert row.editor.accessibleName() == row.field.label, key
            if isinstance(row.editor, QLineEdit):
                assert row.editor.fontMetrics().horizontalAdvance(row.editor.text()) < row.editor.width() - 18
            elif isinstance(row.editor, QComboBox):
                widest = max(
                    row.editor.fontMetrics().horizontalAdvance(row.editor.itemText(n))
                    for n in range(row.editor.count())
                )
                assert widest < row.editor.width() - 34, key
            else:
                assert row.editor.width() >= row.editor.sizeHint().width(), key

    def test_every_field_can_be_reached_with_the_tab_key(self, dialog, qapp):
        window = dialog()
        for n, (_, fields) in enumerate(TABS):
            window.tabs.setCurrentIndex(n)
            window.save.setFocus()
            reached = set()
            for _ in range(2 * len(fields) + 8):
                QTest.keyClick(window.focusWidget(), Qt.Key.Key_Tab)
                reached.add(window.focusWidget())
            missing = [f.key for f in fields if window.rows[f.key].editor not in reached]
            assert not missing

    def test_space_toggles_a_switch(self, dialog):
        window = dialog()
        switch = window.rows["rules.double_after_split"].editor
        switch.setFocus()
        QTest.keyClick(switch, Qt.Key.Key_Space)
        assert save(window).rules.double_after_split is True

    def test_the_mouse_wheel_does_not_change_a_choice(self, dialog, qapp):
        window = dialog()
        decks = window.rows["rules.decks"].editor
        middle = QPointF(decks.rect().center())
        turn = QWheelEvent(
            middle, decks.mapToGlobal(middle), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )  # fmt: skip
        qapp.sendEvent(decks, turn)
        assert save(window).rules.decks == 8

    def test_global_hotkeys_are_explained(self, dialog):
        window = dialog()
        said = " ".join(label.text() for label in window.findChildren(QLabel))
        assert hotkey_note(sys.platform) in said

    @pytest.mark.parametrize(
        ("platform", "wording"),
        [
            ("linux", ("Ctrl + Alt + 5", "text console")),
            ("win32", ("Ctrl + Alt + 5", "Only the left Alt key")),
            ("darwin", ("Control + Option + 5",)),
        ],
    )
    def test_every_system_has_its_own_explanation(self, platform, wording):
        note = hotkey_note(platform)
        assert all(part in note for part in (*wording, "only listens"))


class TestTheTrainersTable:
    def test_early_surrender_can_be_chosen(self, dialog):
        window = dialog()
        editor = window.rows["rules.surrender"].editor
        editor.setCurrentIndex(editor.findText("early: before the peek"))
        assert save(window).rules.surrender is SurrenderRule.EARLY

    def test_one_click_fills_in_its_rules(self, dialog):
        box = dialog()
        box.trainer.click()
        config, problems = box.read()
        assert problems == {}
        assert config == for_blackjacktrainer(AppConfig())

    def test_nothing_is_kept_until_save(self, dialog):
        box = dialog()
        box.trainer.click()
        box.cancel.click()
        assert box.result_config() is None

    def test_save_keeps_them_and_what_else_was_typed(self, dialog):
        box = dialog()
        enter(box, "betting.bankroll", "2500")
        box.trainer.click()
        box.save.click()
        saved = box.result_config()
        assert saved.rules == for_blackjacktrainer(AppConfig()).rules
        assert (saved.betting.bankroll, saved.betting.max_bet) == (2500, 1000)

    def test_what_was_wrong_is_mended_by_it(self, dialog):
        box = dialog()
        enter(box, "betting.max_bet", "1")
        assert box.rows["betting.max_bet"].message.text()
        box.trainer.click()
        assert not box.rows["betting.max_bet"].message.text()

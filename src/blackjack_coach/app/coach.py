"""The app itself: owns the game, the windows and everything that runs beside them.

Everything in this file happens on the window's thread, and nothing in it takes long. Pictures are taken and
read on threads (``eyes``), maths and training run in processes (``brain``, ``workers``), files are written by a
thread of their own. What they find out comes back as signals. After every change the complete state of the panel
is put together anew and shown; the windows keep no state themselves.

The app gives advice. It has no way to click, type or bet anywhere.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import ceil, inf
from pathlib import Path
from typing import Any

from PySide6.QtCore import QBuffer, QEvent, QIODevice, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox, QWidget

from .. import config as settings
from .. import engine, paths
from ..config import AppConfig, for_blackjacktrainer
from ..interfaces import (
    LABEL_TO_VALUE,
    NOTHING,
    Action,
    Advice,
    AnswerMove,
    AnswerShuffle,
    AppCommand,
    BetAdvice,
    BettingConfig,
    Calibration,
    CardQuestion,
    CardRelabelled,
    CardSeen,
    CorrectCard,
    EdgeEstimate,
    ForgetDecisions,
    HandQuery,
    HandView,
    Level,
    Mode,
    NewRound,
    PanelState,
    PlayedRound,
    Rect,
    Report,
    ReportAction,
    ReportState,
    ReviewState,
    Shuffle,
    ShuffleSeen,
    TableEvent,
    TotalQuestion,
    Undo,
    UserCommand,
    Zone,
)
from ..reckoning import reckon
from ..ui import (
    GlobalHotkeys,
    ManualPad,
    ReportWindow,
    ReviewWindow,
    SettingsDialog,
    SidePanel,
    calibrate,
)
from ..ui.windows import ToolWindow
from ..ui.wording import a_card
from ..vision.capture import units_captured
from ..vision.memory import TableLook
from ..vision.rows import look_at
from . import problem
from .aside import step_aside
from .brain import Brain
from .diary import Diary, give_way
from .eyes import Eyes, Sighting
from .money import Bankroll
from .quiz import Question, Quiz, question
from .session import AnswerIsDone, Draft, GameSession, price_decisions
from .voice import Voice, system_player
from .workers import Refusal, Worker

log = logging.getLogger(__name__)

#: So many of the cards typed in last are listed, to be taken back.
_LISTED = 20
#: So long the table may be without a card before the panel says so, in seconds.
_LONG_EMPTY = 120.0
#: What the table looks like goes on file so many seconds after the last time, if there is anything new to it.
_BETWEEN_LOOKS = 60.0
#: A message about something that happened stays so many seconds, and longer for a longer text.
_NOTICE, _NOTICE_PER_LETTER = 4.0, 0.07
#: Covering this share of the dealer's or the player's area is worth a warning.
_COVERS = 0.05

#: Said for as long as it is so.
_SETTINGS_HELD = (
    "Your settings cannot be read now. I use the usual ones and save none. Please start me again."
)
_BALANCE_HELD = "Your saved balance cannot be read now. Start me again, or correct the balance in the menu."
_BALANCE_LOST = "Your saved balance was damaged. I start from your bankroll. You can correct it in the menu."
_WHAT_WAS_WRONG = """What was wrong? A few words are enough, such as: the 3 was read as a 5.

The last pictures of the table, what was read in them, what the panel showed and the log
then go into one file {}. The app sends it nowhere."""

_GEOMETRY = {QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide}
#: So many seconds after one of our windows has been moved or closed, a picture may still show it at its old place.
_FADES = 0.3


def choose_table(parent: QWidget) -> Calibration | None:
    """Let the user choose the table, with the boxes for cards placed around the cards that lie on it."""
    return calibrate(parent, look=look_at)


def ask_amount(parent: QWidget, question: str, value: float) -> float | None:
    """An amount of money, or None if the user would rather not say."""
    amount, answered = QInputDialog.getDouble(parent, "Blackjack Coach", question, value, 0.0, 1e12, 2)
    return amount if answered else None


def ask_yes(parent: QWidget, question: str) -> bool:
    """A yes or a no. Closing the question is a no."""
    buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
    box = QMessageBox(QMessageBox.Icon.Question, "Blackjack Coach", question, buttons, parent)
    box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    return box.exec() == QMessageBox.StandardButton.Yes


def ask_text(parent: QWidget, question: str) -> str | None:
    """Some lines of text, which may be empty. None if the question was closed."""
    text, answered = QInputDialog.getMultiLineText(parent, "Blackjack Coach", question)
    return text if answered else None


@dataclass(frozen=True, slots=True)
class _Saved:
    """What is on file since the app was closed."""

    money: Bankroll
    right_first: bool = False  # split hands were played from the right
    complaint: str = ""


def _saved_money(betting: BettingConfig) -> _Saved:
    """The balance when the app was closed. The bankroll of the settings, if that has changed since."""
    afresh = Bankroll(betting.bankroll, min_bet=betting.min_bet)
    try:
        kept = json.loads(paths.read_file(paths.bankroll_file()))
        balance, counted = betting.bankroll, None
        if kept["bankroll"] == betting.bankroll and abs(kept["balance"]) < 1e15:
            balance = float(kept["balance"])
        if kept["last"] is not None:
            mine, dealer = kept["last"]
            counted = tuple(map(int, mine)), tuple(map(int, dealer))
        money = Bankroll(balance, min_bet=betting.min_bet, counted=counted)
        return _Saved(money, bool(kept.get("right_first")))
    except FileNotFoundError:
        return _Saved(afresh)
    except OSError:
        log.exception("The saved balance cannot be read, so it will not be written over.")
        return _Saved(afresh, complaint=_BALANCE_HELD)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        log.exception("The saved balance is damaged; starting from the bankroll of the settings.")
        return _Saved(afresh, complaint=_BALANCE_LOST)


def saved_look() -> TableLook | None:
    """What the table looked like when it was last seen. None if that is not known, and then it is learned again."""
    try:
        return TableLook.from_png(paths.read_file(paths.table_file()))
    except FileNotFoundError:
        return None
    except OSError:
        log.exception("The picture of the table cannot be read.")
        return None


@dataclass(frozen=True, slots=True)
class _Notice:
    """Something that has happened. It goes away by itself, and at once when it is no longer true."""

    level: Level
    text: str
    is_true: Callable[[], bool]
    until: float = 0.0

    def from_now_on(self, now: float) -> _Notice:
        return replace(self, until=now + _NOTICE + _NOTICE_PER_LETTER * len(self.text))


@dataclass(frozen=True, slots=True)
class _Written:
    """What the log holds of a round."""

    t: float  # the time that it was recorded with
    moves: int
    ev_lost: float
    drafts: tuple[Draft, ...]

    @property
    def cards(self) -> frozenset[int]:
        """Mine, see ``Draft.numbers``."""
        return frozenset(n for d in self.drafts for n in d.numbers)


@dataclass(frozen=True, slots=True)
class Retrain:
    """Train the card recogniser with the user's corrections. Takes about a minute."""

    corrections: Path
    models: Path

    def answer(self) -> Any:
        from ..learning import retrain

        return retrain(self.corrections, self.models)


class Coach(QObject):
    """``start`` shows the windows, ``close`` ends everything. In between everything is a signal."""

    #: Every state of the panel, right after it has been handed to the windows.
    shown = Signal(object)
    #: From the thread for files: a sentence about what went wrong, that everything is written, the sessions before
    #: this one, each with what came of it, together with what came of them all, what the log says of the mistakes, and
    #: where the file about a problem is.
    _file_trouble = Signal(str)
    _files_written = Signal()
    _diary_read = Signal(object, object)
    _log_read = Signal(object)
    _problem_saved = Signal(object)

    def __init__(
        self,
        config: AppConfig,
        *,
        settings_held: bool = False,
        brain: Brain | None = None,
        eyes: Eyes | None = None,
        voice: Voice | None = None,
        choose_table: Callable[[QWidget], Any] = choose_table,
        ask_amount: Callable[[QWidget, str, float], float | None] = ask_amount,
        ask_yes: Callable[[QWidget, str], bool] = ask_yes,
        ask_text: Callable[[QWidget, str], str | None] = ask_text,
    ) -> None:
        super().__init__()
        self.config = config
        saved = _saved_money(config.betting)
        self.session = GameSession(
            config.rules, manual=True, auto_target=config.ui.auto_target, right_first=saved.right_first
        )
        self.brain = brain or Brain(paths.models_dir(), self)
        self.eyes = eyes or Eyes(self)
        self.voice = voice or Voice(system_player(), self._file_trouble.emit)
        self.panel, self.pad = SidePanel(), ManualPad()
        self.report: ReportWindow | None = None  # until somebody wants to see it
        self.review: ReviewWindow | None = None  # the same
        self.hotkeys = GlobalHotkeys(self.handle, self)
        self._choose_table = choose_table
        self._ask_amount = ask_amount
        self._ask_yes = ask_yes
        self._ask_text = ask_text
        self.money = saved.money
        self._balance_trouble = saved.complaint
        #: The user has others than these, in a file that could not be read. So nothing is saved.
        self._settings_held = settings_held
        self._kept: str | None = None  # the money as last written

        self._files = ThreadPoolExecutor(1, thread_name_prefix="files")
        self._corrections: Any = None  # only touched on that thread
        self._decisions: Any = None
        self._teacher: Worker | None = None
        self._started = time.time()
        self._diary = Diary(paths.sessions_dir(), self._started)  # only used on that thread, too
        self._noted: tuple[PlayedRound, ...] = ()  # the rounds as last written there
        self._earlier: tuple[tuple[tuple[float, Report], ...], Report] = (), Report()
        self._reported: object = None  # what the report shows
        self._log_changes = 0  # so many times something was written there, or taken out
        self._reviewed: object = None  # how the log was when it was last read for the review

        self._look = saved_look()  # what is on file about the table
        self._look_kept = -inf  # when it was written
        self._paused = False
        self._trouble = ""  # that keeps us from seeing
        self._empty_since: float | None = None
        self._covering: list[ToolWindow] = []  # those of our windows that hide the dealer's or my cards
        #: At which heights of the table others have had cards: top and bottom, from 0 to 1. And in which shoe.
        self._rows: tuple[int, frozenset[tuple[float, float]]] = 0, frozenset()
        self._on_purpose: dict[ToolWindow, float] = {}  # see _put_there
        self._covered: set[Rect] = set()
        #: Places that our windows have just left, and until when that is so.
        self._uncovered: dict[Rect, float] = {}
        self._notice: _Notice | None = None
        self._doubted_shuffle = False  # the question about a shuffle comes from something on the table
        self.quiz = Quiz()
        #: Test me: the last answer, as long as it is not known whether it was right.
        self._word: tuple[Question, HandQuery, Action] | None = None
        #: For Undo, each answer with the last thing that had happened by then. That may be the move it stands for.
        self._answered: dict[Question, tuple[object, bool]] = {}
        self._answered_at = -inf  # the last one, if the user has done nothing else since
        #: The hands whose best move the user has seen on the panel. Test me does not ask about them any more.
        self._on_show: set[Question] = set()
        self._drafts: list[tuple[int, Draft]] = []  # decisions whose cost is being worked out
        self._logged, self._lost = 0, 0.0
        #: What is on file for each round, to be taken out again if the round turns out otherwise.
        self._written: dict[tuple[int, int], _Written] = {}
        #: The cards of each round that was taken out, by the time and the numbers it was on file with.
        self._replaced: dict[tuple[float, int, int], frozenset[int]] = {}
        self._edge: EdgeEstimate | None = None
        self._version = 0
        self._due = self._in_dialog = self._closed = False
        self._status: tuple[Level, str] = (Level.OK, "")
        self._state_shown = PanelState()

        for window in (self.panel, self.pad):
            window.command.connect(self.handle)
        QApplication.instance().installEventFilter(self)  # for all windows, see _cover_windows
        self.panel.moved.connect(self._panel_moved)
        self.pad.moved.connect(lambda x, y: self._remember(pad_pos=(x, y)))
        for window in (self.panel, self.pad):
            window.moved.connect(lambda *_, window=window: self._put_there(window))
        self.brain.news.connect(self._news)
        self.eyes.saw.connect(self._saw)
        self.eyes.trouble.connect(self._cannot_see)
        self.eyes.note.connect(self._warn)
        self.eyes.in_view.connect(self._cards_in_view)
        self.eyes.moved.connect(self._table_moved)
        self.hotkeys.failed.connect(self._warn)
        self._file_trouble.connect(self._warn, Qt.ConnectionType.QueuedConnection)
        self._files_written.connect(self._teach, Qt.ConnectionType.QueuedConnection)
        self._diary_read.connect(self._know_earlier, Qt.ConnectionType.QueuedConnection)
        self._log_read.connect(self._show_review, Qt.ConnectionType.QueuedConnection)
        self._problem_saved.connect(self._say_where_it_is, Qt.ConnectionType.QueuedConnection)
        self._fading = QTimer(self, singleShot=True)
        self._fading.timeout.connect(self._cover_windows)
        self._clock = QTimer(self, interval=500)
        self._clock.timeout.connect(self._tick)

    # .. beginning and end ..

    def start(self, mode: Mode | None = None) -> None:
        from ..learning import DecisionLog

        self.brain.start(self.config.rules)
        self._decisions = DecisionLog(paths.decision_log())
        self.pad.set_rules(self.config.rules)
        ui = self.config.ui
        self.panel.fold(ui.compact)
        self.panel.places = {False: ui.panel_pos, True: ui.compact_pos}
        for window, place in ((self.panel, self.panel.places[ui.compact]), (self.pad, ui.pad_pos)):
            window.setWindowOpacity(ui.opacity)
            window.place(place)
        self.panel.show()
        if ui.global_hotkeys:
            self.hotkeys.start()
        if (mode or ui.start_mode) is Mode.SCREEN and self.config.vision.calibration is not None:
            self._watch()
        else:
            self.pad.show()
        self._clock.start()
        self._refresh()

    def close(self) -> None:
        """Stop everything and write down what is still open."""
        if self._closed:
            return
        # The windows report a move only when they have come to rest, and that may be too late now.
        self._panel_moved(*self.panel.own_place.toTuple())
        self._remember(pad_pos=self.pad.own_place.toTuple())
        self._closed = True
        QApplication.instance().removeEventFilter(self)
        self._clock.stop()
        self._fading.stop()
        for window in self._windows:
            window.hide()
        self.hotkeys.stop()
        self.voice.close()
        self._keep_look(at_once=True)
        self.eyes.stop(wait=1.0)
        self.brain.close()
        if self._teacher is not None:
            self._teacher.close()
        self._files.shutdown()
        if self._decisions is not None:
            self._decisions.close()

    @property
    def _windows(self) -> list[ToolWindow]:
        return [window for window in (self.panel, self.pad, self.report, self.review) if window is not None]

    # .. what the user does ..

    @property
    def mode(self) -> Mode:
        return Mode.MANUAL if self.session.manual else Mode.SCREEN

    def handle(self, command: UserCommand) -> None:
        """Everything the panel, the pad and the hotkeys say."""
        if self._closed:
            return
        match command:
            case AppCommand():
                self._app_command(command)
                return
            case ForgetDecisions(t=t, shoe=shoe, round=number):
                self._forget_decisions(t, shoe, number)
                return
            case AnswerMove() | ReportAction() if self._is_double_click():
                return
            case AnswerMove(action=action):
                self._is_answer(action)
                return
            case ReportAction(action=action) if self._is_answer(action):
                return
        self._answered_at = -inf
        if isinstance(command, Undo) and self._took_back_an_answer():
            return
        self._take_my_word()
        if self.session.starts_a_round(command):
            self._offer_the_next_bet()  # as before "New round": the bet goes with what is known before this card
        match command:
            case CorrectCard(card_id=card_id, label=label):
                self._keep_correction(card_id, label)
                if (number := self.session.number_on_screen(card_id)) is not None:
                    self.eyes.settle(number, label)
            case Shuffle():
                self.eyes.teach_shuffle(time.monotonic())
            case AnswerShuffle(shuffled=yes):
                if yes and self._doubted_shuffle:
                    self.eyes.teach_shuffle(time.monotonic())
                self._doubted_shuffle = False
        self.session.handle(command)
        self._something_happened()

    def _app_command(self, command: AppCommand) -> None:
        if command is AppCommand.QUIT:
            self.close()
            QApplication.quit()
            return
        if self._in_dialog:  # a hotkey or the panel, while a dialog waits for an answer
            return
        match command:
            case AppCommand.TOGGLE_PAUSE:
                self._pause(not self._paused)
            case AppCommand.SHOW_PAD:
                self.pad.setVisible(not self.pad.isVisible())
                self._step_aside(self.pad)
            case AppCommand.MODE_MANUAL:
                self._type_cards()
            case AppCommand.COMPACT:
                self._remember(compact=not self.config.ui.compact)
                self.panel.fold(self.config.ui.compact)
                self._on_purpose.pop(self.panel, None)
                self._step_aside(self.panel)
            case AppCommand.TEST_ME:
                self._remember(test_me=not self.config.ui.test_me)
            case AppCommand.VOICE:
                self._remember(voice=not self.config.ui.voice)
                if self.config.ui.voice:
                    self.voice.hello()
            case AppCommand.REVIEW:
                self._open_review()
            case AppCommand.REPORT:
                self._open_report()
            case AppCommand.PROBLEM:
                self._report_a_problem()
            case AppCommand.MODE_SCREEN if self.mode is Mode.SCREEN:
                self._pause(False)
            case AppCommand.MODE_SCREEN if self.config.vision.calibration is not None:
                self._watch()
            case AppCommand.MODE_SCREEN | AppCommand.CALIBRATE:
                self._calibrate()
            case AppCommand.SETTINGS:
                self._change_settings()
            case AppCommand.TRAINER_RULES:
                self._set_up_the_trainers_table()
            case AppCommand.RETRAIN:
                self._retrain()
            case AppCommand.CORRECT_BALANCE:
                if (amount := self._ask("What is your balance now?", self.money.balance)) is not None:
                    self._balance_is(amount)
            case AppCommand.CHANGE_BET:
                question = (
                    "What did you bet on the round on the table?"
                    if self.money.on_a_round
                    else "What will you bet on the next round?"
                )
                asked = self.money.about()  # the game goes on while the question is open
                if (amount := self._ask(question, self.money.stake)) is not None:
                    self.money.say(amount, asked)
                    self._keep_money()
        self.refresh_soon()

    # .. test me ..

    def _is_double_click(self) -> bool:
        """Its first half was an answer. The second one is none to the question that comes next, and does not say that
        I have done what I had just said."""
        return time.monotonic() - self._answered_at < QApplication.doubleClickInterval() / 1000

    def _is_answer(self, action: Action) -> bool:
        """The first thing that the user says about a hand is what they would do, on whichever key they say it."""
        hand = self.session.active_hand
        query = self.session.queries().get(hand)
        if query is None or not self.config.ui.test_me:
            return False
        asked = self._question(hand, query.cards)
        if asked in self._on_show or not self.quiz.answer(asked, query, action, self.config.rules):
            return False
        self._word = asked, query, action
        self._answered[asked] = self.session.last_thing, False
        self._answered_at = time.monotonic()
        self._log_this_round_anew()
        self._weigh_my_word()
        self._something_happened()
        return True

    def _took_back_an_answer(self) -> bool:
        """Undo takes back what the user has said last, if nothing has happened since. Without this it would take a
        card away that lies on the table."""
        last = self.session.last_thing
        said = [(asked, moved) for asked, (after, moved) in self._answered.items() if after is last]
        if not said or not self.config.ui.test_me:
            return False
        asked, moved = said[-1]
        if self.quiz.guess(asked) is not None:
            self._on_show.add(asked)
        del self._answered[asked]
        self.quiz.take_back(asked)
        self._log_this_round_anew()
        self._word = None
        if moved:
            self.session.handle(Undo())
        self._something_happened()
        return True

    def _weigh_my_word(self) -> None:
        """An answer that names the best move says what is done now, too. After any other one the panel shows a better
        move, and that is what will be played: if it is not, the user can say so."""
        if self._word is None:
            return
        asked, query, _ = self._word
        if self.brain.about_hand(query) is None:
            return  # it takes a moment
        self.quiz.judge(self._advice)
        guess = self.quiz.guess(asked)
        if guess is None or guess.right:  # None: the maths has no answer, so nobody will name a better move
            self._take_my_word()
        self._word = None

    def _take_my_word(self) -> None:
        """What the user has said is what they did. That goes for an answer, too, if the game went on before the maths
        could name a better move."""
        if self._word is None:
            return
        asked, _, action = self._word
        self._word = None
        hand = self.session.active_hand
        now = self.session.queries().get(hand)
        if now is not None and self._question(hand, now.cards) == asked:
            self.session.handle(AnswerIsDone(action))
            self._answered[asked] = self.session.last_thing, True
            self._something_happened()

    def _question(self, hand: int, cards: Iterable[int]) -> Question:
        return question(self.session.numbers_of_hand(hand), cards, self.session.dealer_up or 0)

    def _type_cards(self) -> None:
        self._keep_look(at_once=True)
        self.eyes.stop()
        self._paused, self._trouble, self._empty_since = False, "", None
        self.session.set_manual(True)
        self._cover_windows()
        self.pad.show()
        self._remember(start_mode=Mode.MANUAL)

    def _watch(self, *, just_chosen: bool = False) -> None:
        """Follow the table on the screen. The first look comes in a moment."""
        self._paused, self._trouble = False, ""
        self._empty_since = time.monotonic()
        self.session.set_manual(False)
        self.pad.hide()
        if self._step_aside(*self._windows, all_of_it=just_chosen):
            self.notice(
                "I have moved aside to see the cards.",
                is_true=lambda: not self._covering and not self._hiding,
            )
        self._cover_windows()
        if just_chosen:
            self._rows = 0, frozenset()
            self._forget_look()
        else:
            self._keep_look(at_once=True)
        vision = self.config.vision
        self.eyes.start(vision.calibration, vision, just_chosen=just_chosen, look=self._look)
        self._remember(start_mode=Mode.SCREEN)

    def _pause(self, paused: bool) -> None:
        if self.mode is Mode.SCREEN:
            self._paused = paused
            self._empty_since = None if paused else time.monotonic()
            self.eyes.pause(paused)

    def _calibrate(self) -> None:
        self.eyes.pause(True)  # the selector covers the table
        self._in_dialog = True
        try:
            chosen = self._choose_table(self.panel)
        finally:
            self._in_dialog = False
        if self._closed:  # in the meantime
            return
        if chosen is None:
            self.eyes.pause(self._paused)
            return
        self.config = replace(self.config, vision=replace(self.config.vision, calibration=chosen))
        self._save_settings()
        self._watch(just_chosen=True)

    def _change_settings(self) -> None:
        self._in_dialog = True
        try:
            new = SettingsDialog(self.config, self.panel).result_config()
        finally:
            self._in_dialog = False
        if new is not None and not self._closed:
            # The windows and the table may have been moved while the dialog was open.
            ui, table = self.config.ui, self.config.vision.calibration
            places = {"panel_pos": ui.panel_pos, "compact_pos": ui.compact_pos, "pad_pos": ui.pad_pos}
            new = replace(new, ui=replace(new.ui, **places))
            self.apply(replace(new, vision=replace(new.vision, calibration=table)))

    def first_start(self) -> None:
        """On a computer that has no settings yet, offer the trainer's table, once."""
        self._in_dialog = True
        try:
            yes = self._ask_yes(
                self.panel,
                "Do you play at blackjacktrainer.fyi?\n\nYes fills in its table: 6 decks, the dealer hits soft 17, "
                "double after split, late surrender. No keeps 8 decks and a dealer who stands. All of it can be "
                "changed under Settings.",
            )
        finally:
            self._in_dialog = False
        if self._closed:
            return
        if yes:
            self._set_up_the_trainers_table()
        self._save_settings()  # there are settings now

    def _set_up_the_trainers_table(self) -> None:
        """Its rules, then what there is to bet with, then where its table is, as far as that is not known."""
        self.apply(for_blackjacktrainer(self.config))
        if (amount := self._ask("What is your balance at the table?", self.money.balance)) is not None:
            self._balance_is(amount)
        if self._closed:
            return
        self.notice("Set up for blackjacktrainer.fyi: 6 decks, dealer hits soft 17, late surrender.")
        if self.config.vision.calibration is None:
            self._calibrate()

    def _ask(self, question: str, value: float) -> float | None:
        self._in_dialog = True
        try:
            amount = self._ask_amount(self.panel, question, value)
        finally:
            self._in_dialog = False
        return None if self._closed else amount

    def apply(self, new: AppConfig) -> None:
        """Use other settings from now on. The cards seen so far stay counted."""
        old, self.config = self.config, new
        self.money.min_bet = new.betting.min_bet
        if new.betting.bankroll != old.betting.bankroll:
            self._balance_is(new.betting.bankroll)
        if new.rules != old.rules:
            self.brain.use_rules(new.rules)
            self.session.set_rules(new.rules)
            self.pad.set_rules(new.rules)
            self._edge = None
            self._count_money()  # the round on the table is settled by these rules
        self.session.auto_target = new.ui.auto_target
        for window in self._windows:
            window.setWindowOpacity(new.ui.opacity)
        if new.ui.global_hotkeys != old.ui.global_hotkeys:
            (self.hotkeys.start if new.ui.global_hotkeys else self.hotkeys.stop)()
        if new.vision != old.vision and self.mode is Mode.SCREEN:
            self._watch()
        self._save_settings()
        self._something_happened()

    # .. what the others say ..

    def _saw(self, sighting: Sighting) -> None:
        if self.session.manual:
            return
        if any(_goes_on(event) for event in sighting.events):
            self._take_my_word()
        self._doubted_shuffle |= any(_doubtful(event) for event in sighting.events)
        if sighting.first_look:
            if not sighting.cards:
                self.money.table_was_empty()
            self.session.first_look(sighting.events)
        else:
            for event in sighting.events:
                if isinstance(event, NewRound) and self.session.cards_on_table:
                    self._offer_the_next_bet()
                if isinstance(event, CardRelabelled) and event.total:
                    self._say_what_the_total_told(event)
                self.session.handle(event)
        self._see_where_others_sit(sighting.events)
        self._something_happened()

    def _say_what_the_total_told(self, event: CardRelabelled) -> None:
        """The table prints what the hand makes, and so this card must have been misread."""
        was = self.session.label_on_screen(event.card_id)
        if was is not None and was != event.label:
            was = "ace" if was == "A" else was
            self.notice(
                f"The table says {event.total}, so the {was} is {a_card(event.label)}.",
                is_true=lambda: self.session.label_on_screen(event.card_id) == event.label,
            )

    def _cannot_see(self, why: str) -> None:
        self._trouble = why
        self.refresh_soon()

    def _cards_in_view(self, number: int) -> None:
        self._empty_since = None if number else time.monotonic()

    def _table_moved(self, region: Rect) -> None:
        """The simulator's window lies somewhere else now, and the eyes have followed it."""
        chosen = self.config.vision.calibration
        if chosen is not None:
            calibration = replace(chosen, region=region)
            self.config = replace(self.config, vision=replace(self.config.vision, calibration=calibration))
            self._save_settings()
            self._step_aside(*self._windows)
            self._cover_windows()
            self.notice("The table has moved. I am following it.")

    def _news(self) -> None:
        """The brain knows something new."""
        self._weigh_my_word()
        self._log_decisions()
        self._keep_money()
        self.refresh_soon()

    def _tick(self) -> None:
        """Messages come and go with time, and the table gets to be known better."""
        self._keep_look()
        if self._find_status() != self._status:
            self.refresh_soon()

    def notice(
        self, text: str, level: Level = Level.OK, *, is_true: Callable[[], bool] = lambda: True
    ) -> None:
        """Tell the user something that happened."""
        self._notice = _Notice(level, text, is_true).from_now_on(time.monotonic())
        self.refresh_soon()

    def _warn(self, text: str) -> None:
        self.notice(text, Level.WARN)

    # .. learning ..

    def _keep_correction(self, card_id: int, label: str | None) -> None:
        """Save what the user calls a card, together with its picture. Typed cards have none."""
        if not self.config.learning.save_corrections:
            return
        asked = any(isinstance(q, CardQuestion) and q.card_id == card_id for q in self.session.questions())
        patch, predicted, confidence = self.session.card_image(card_id)
        if patch is None:
            return
        kind = "asked" if asked else "fixed"
        self._with_files(
            "The correction could not be saved",
            lambda: self._store().add(patch, label or "junk", predicted, min(1.0, confidence), kind),
        )

    def _store(self) -> Any:
        if self._corrections is None:
            from ..learning import CorrectionStore

            self._corrections = CorrectionStore(paths.corrections_dir())
        return self._corrections

    def _retrain(self) -> None:
        if self._teacher is None:
            self._teacher = Worker("retraining", self, tries=1)
            self._teacher.answered.connect(self._retrained)
            self._files.submit(self._files_written.emit)  # first the corrections given a moment ago

    def _teach(self) -> None:
        if self._teacher is not None:
            self._teacher.ask(Retrain(paths.corrections_dir(), paths.models_dir()))

    def _retrained(self, _: object, report: Any) -> None:
        assert self._teacher is not None
        self._teacher.close()
        self._teacher.deleteLater()
        self._teacher = None
        if not isinstance(report, Refusal) and report.installed:
            self.eyes.reload_model()
        self.notice(report.reason, Level.WARN if isinstance(report, Refusal) else Level.OK)

    def _log_decisions(self) -> None:
        """Write down every finished round for which the engine has worked out what the moves were worth.

        Where the user was tested, the log gets what they said. The money follows what they did.
        """
        self._drafts += self.session.collect_decisions()
        for shoe, number, drafts in self.session.take_rewrites():
            self._unwrite(shoe, number)
            self.money.judge(shoe, number)
            self._drafts += [(shoe, d) for d in drafts]
        waiting = []
        for shoe, number in dict.fromkeys((shoe, d.round) for shoe, d in self._drafts):
            known = [d for s, d in self._drafts if (s, d.round) == (shoe, number)]
            drafts = [d for d in known if d.made]
            self.money.judge(shoe, number, unjudged=len(drafts))
            if not self.config.learning.log_decisions:
                continue
            said = [d for d in map(self.quiz.as_said, known) if d.made]
            answers = {d.query: self.brain.cost_of_moves(d.query) for d in (*drafts, *said)}
            if None in answers.values():
                waiting += [(shoe, d) for d in known]
                continue
            done, records = (
                price_decisions(
                    [d for d in which if isinstance(answers[d.query], Advice)],
                    answers.get,
                    self.config.rules,
                    shoe=shoe,
                    now=time.time(),
                )
                for which in (drafts, said)
            )
            costs = [record.ev_loss for record in done]
            self.money.judge(
                shoe,
                number,
                moves=len(costs),
                mistakes=sum(c > NOTHING for c in costs),
                ev_lost=sum(costs),
                # A hit and a stand may be one move, a double.
                unjudged=sum(not isinstance(answers[d.query], Advice) for d in drafts),
            )
            for record in records:
                self._decisions.record(record)
                self._logged += 1
                self._lost += record.ev_loss
            if records:
                self._log_changes += 1
                lost = sum(r.ev_loss for r in records)
                self._written[shoe, number] = _Written(records[0].t, len(records), lost, tuple(known))
        self._drafts = waiting

    def _log_this_round_anew(self) -> None:
        """If it had seemed to be over, it is in the log already, by what I had said until then."""
        key = shoe, number = self.session.shoe, self.session.round
        if written := self._written.get(key):
            self._unwrite(shoe, number)
            self._drafts += [(shoe, d) for d in written.drafts]

    def _unwrite(self, shoe: int, number: int) -> None:
        """What the log knows of this round so far is wrong."""
        self._drafts = [(s, d) for s, d in self._drafts if (s, d.round) != (shoe, number)]
        if written := self._written.pop((shoe, number), None):
            self._replaced[written.t, shoe, number] = written.cards
            self._decisions.forget(written.t, shoe, number)
            self._log_changes += 1
            self._logged -= written.moves
            self._lost = max(0.0, self._lost - written.ev_lost)

    def _forget_decisions(self, t: float, shoe: int, number: int) -> None:
        """The cards of this round were read wrong, says the review. It may be one of an earlier session: shoes and
        rounds are counted anew in each, but no two rounds were recorded at the same time."""
        written, cards = self._written.get((shoe, number)), self._replaced.get((t, shoe, number))
        if written is not None and written.t == t:
            self._take_out(shoe, number)
        elif (
            cards is not None
        ):  # it was put right since the review has shown it, and may have other numbers now
            known = [(key, other.cards) for key, other in self._written.items()]
            known += [((s, d.round), frozenset(d.numbers)) for s, d in self._drafts]
            for key in {key for key, others in known if cards & others}:
                self._take_out(*key)
        elif self._decisions is not None:
            self._decisions.forget(t, shoe, number)
            self._log_changes += 1
        self.refresh_soon()

    def _take_out(self, shoe: int, number: int) -> None:
        self._unwrite(shoe, number)
        self.money.forget(shoe, number)
        self._keep_money()

    @property
    def _unwritten(self) -> tuple[int, float]:
        """Decisions that the log cannot write for now: how many, and what they cost."""
        return self._decisions.waiting if self._decisions is not None else (0, 0.0)

    # .. files ..

    def _panel_moved(self, x: int, y: int) -> None:
        """The full and the small panel each have their own place."""
        self._remember(**{"compact_pos" if self.panel.small else "panel_pos": (x, y)})

    def _remember(self, **places: Any) -> None:
        """Keep something about the windows for the next start."""
        if self._closed:
            return
        ui = replace(self.config.ui, **places)
        if ui != self.config.ui:
            self.config = replace(self.config, ui=ui)
            self._save_settings()

    def _save_settings(self) -> None:
        config = self.config
        self._save("The settings could not be saved", lambda: settings.save(config))

    def _keep_look(self, *, at_once: bool = False) -> None:
        """Write down what the table looks like by now, so that it is found again when the app is next started,
        wherever it is then."""
        look, now = self.eyes.look, time.monotonic()
        if look is None or (self._look is not None and look.picture is self._look.picture):
            return
        if at_once or now - self._look_kept >= _BETWEEN_LOOKS:
            self._look, self._look_kept = look, now
            self._save(
                "The picture of the table could not be saved",
                lambda: paths.replace_file(paths.table_file(), look.as_png()),
            )

    def _forget_look(self) -> None:
        """It is another table, or there is something wrong with what is known about it."""
        self._look, self._look_kept = None, -inf
        self._save(
            "The picture of the last table could not be deleted",
            lambda: paths.table_file().unlink(missing_ok=True),
        )

    def _save(self, complaint: str, job: Callable[[], None]) -> None:
        """Change what is read at the next start. It all goes with the settings, and is no good without them."""
        if not self._settings_held:
            self._with_files(complaint, job)

    def _with_files(self, complaint: str, job: Callable[[], None]) -> None:
        def attempt() -> None:
            try:
                job()
            except Exception as problem:  # a full disk must not end the game
                log.exception(complaint)
                # Without the path of the file: there is no room for it, and the name of the user is in it.
                reason = getattr(problem, "strerror", None) or problem
                self._file_trouble.emit(f"{complaint}: {reason}"[:90])

        self._files.submit(attempt)

    # .. our own windows on the watched part of the screen ..

    def eventFilter(self, thing: QObject, event: QEvent) -> bool:
        if event.type() in _GEOMETRY and isinstance(thing, QWidget) and thing.isWindow():
            self._cover_windows()
        return False

    def _cover_windows(self) -> None:
        """Say where our windows are, so that nothing on them is taken for something on the table: no card, and not the
        word "shuffles" in the settings. That goes for all of them, also dialogs, menus and hints."""
        if self._closed:
            return
        now = time.monotonic()
        places = {on_screen(w) for w in QApplication.topLevelWidgets() if w.isVisible()}
        # It takes a moment until a window that was moved or closed is gone from the screen.
        self._uncovered = {place: until for place, until in self._uncovered.items() if until > now}
        self._uncovered |= dict.fromkeys(self._covered - places, now + _FADES)
        self._covered = places
        if self._uncovered and not self._fading.isActive():
            self._fading.start(ceil(1000 * _FADES) + 1)
        self.eyes.cover([*places, *self._uncovered])
        chosen = self.config.vision.calibration
        shown = [window for window in self._windows if window.isVisible() and chosen is not None]
        self._covering = [w for w in shown if _share_covered(chosen, on_screen(w)) > _COVERS]

    def _see_where_others_sit(self, events: Iterable[TableEvent]) -> None:
        places = [e.place for e in events if isinstance(e, CardSeen) and e.zone is Zone.OTHER and e.place]
        if places and (table := self.config.vision.calibration) is not None:
            shoe, rows = self._rows
            high = table.region.h
            new = {(round(place.y / high, 2), round(place.bottom / high, 2)) for place in places}
            self._rows = self.session.shoe, rows | new if shoe == self.session.shoe else frozenset(new)

    @property
    def _hiding(self) -> list[ToolWindow]:
        """Those of our windows under which others may have cards. Nobody else knows that these are not counted."""
        table, (shoe, rows) = self.config.vision.calibration, self._rows
        if table is None or shoe != self.session.shoe:
            return []
        return [
            window
            for window in self._windows
            if window.isVisible() and any(_hides_a_seat(table, row, on_screen(window)) for row in rows)
        ]

    def _step_aside(self, *windows: ToolWindow, all_of_it: bool = False) -> bool:
        """Our windows give way to the cards, and with ``all_of_it`` to all of the table. Has one of them moved?"""
        table = self.config.vision.calibration
        if self.mode is not Mode.SCREEN or table is None:
            return False
        shown = [window for window in self._windows if window.isVisible()]
        moved = []
        for window in shown:
            if window in windows:
                others = [other for other in shown if other is not window]
                on_purpose = 0.0 if all_of_it else self._on_purpose.get(window, 0.0)
                moved.append(step_aside(window, table, others, all_of_it=all_of_it, on_purpose=on_purpose))
        return any(moved)

    def _put_there(self, window: ToolWindow) -> None:
        """The user has moved one of our windows. So much of the cards as it covers there, it may cover."""
        table = self.config.vision.calibration
        watching = self.mode is Mode.SCREEN and table is not None
        self._on_purpose[window] = _share_covered(table, on_screen(window)) if watching else 0.0

    # .. the session report ..

    def _open_report(self) -> None:
        if self.report is None:
            self.report = self._place(ReportWindow())
            self._with_files("The earlier sessions could not be read", self._read_diary)
        self._fill_report()
        self.report.show()
        self.report.raise_()
        self._step_aside(self.report)

    def _place[T: ToolWindow](self, window: T) -> T:
        """A window that is opened for the first time."""
        window.setWindowOpacity(self.config.ui.opacity)
        window.place(None)
        window.moved.connect(lambda *_: self._put_there(window))
        return window

    def _fill_report(self) -> None:
        what = played, _ = self.money.played, self._earlier
        if what != self._reported:
            self._reported = what
            earlier, of_them = self._earlier
            everything = reckon(played, since=of_them)
            self.report.render(ReportState(reckon(played), self._started, earlier, everything))

    def _read_diary(self) -> None:
        """On the thread for files: a long diary takes a moment."""
        sessions, of_them = [], Report()
        for session in self._diary.earlier():
            give_way()
            sessions.append((session.started, reckon(session.rounds)))
            of_them = reckon(session.rounds, since=of_them)
        self._diary_read.emit(tuple(sessions), of_them)

    def _know_earlier(self, sessions: tuple[tuple[float, Report], ...], of_them: Report) -> None:
        self._earlier = sessions, of_them
        self.refresh_soon()

    # .. the review of the mistakes ..

    def _open_review(self) -> None:
        if self.review is None:
            self.review = self._place(ReviewWindow())
            self.review.command.connect(self.handle)
        self._reviewed = None
        self.review.show()
        self.review.raise_()
        self._step_aside(self.review)

    def _read_log(self) -> None:
        """Ask the log for the mistakes, if it holds something else than last time. It may take a moment."""
        logging = self.config.learning.log_decisions
        now = self._log_changes, logging
        if now == self._reviewed:
            return
        self._reviewed = now
        decisions = self._decisions

        def read() -> None:
            try:
                session, everything = decisions.review(mine=True), decisions.review()
            except Exception:
                self._log_read.emit(ReviewState(logging=logging, unreadable=True))
                raise
            self._log_read.emit(ReviewState(session, everything, logging))

        self._with_files("The log could not be read", read)

    def _show_review(self, state: ReviewState) -> None:
        if self.review is not None and not self._closed:
            self.review.render(state)

    # .. something went wrong ..

    def _report_a_problem(self) -> None:
        """Pack all that is known about it into one file. How things stand now is what counts: the game goes on while the
        user thinks about what to write.
        """
        evidence = problem.Evidence(
            taken=time.time(),
            clock=time.monotonic(),
            config=self.config,
            state=self._state_shown,
            panel=_as_png(self.panel),
            shots=self.eyes.shots,
            story=self.session.story.told,
            journal=self.session.journal,
            screens=(*_screens(), *(f"{type(w).__name__} at {on_screen(w)}" for w in self._windows)),
        )
        where = "on your desktop" if paths.desktop() else f"in {problem.place()}"
        self._in_dialog = True
        try:
            note = self._ask_text(self.panel, _WHAT_WAS_WRONG.format(where))
        finally:
            self._in_dialog = False
        if note is not None and not self._closed:
            self._with_files(
                "The problem could not be saved",
                lambda: self._problem_saved.emit(problem.save(evidence, note)),
            )

    def _say_where_it_is(self, file: Path) -> None:
        where = "on your desktop" if file.parent == paths.desktop() else "in the data folder, under problems"
        self.notice(f"Saved {where}: {file.name}")

    # .. showing ..

    def _something_happened(self) -> None:
        self._log_decisions()
        self._count_money()
        self.refresh_soon()

    def _count_money(self) -> None:
        """Before the panel is shown again, so that the next bet is sized from what is left."""
        session = self.session
        self.money.round_is(session.numbers_on_table)
        forgotten = session.take_forgotten()
        self.money.follow(session.my_rounds(), self.config.rules, forgotten=forgotten)
        self._keep_money()

    def _balance_is(self, amount: float) -> None:
        """So says the user."""
        self.money.correct(amount)
        self._balance_trouble = ""
        self._keep_money()

    def _keep_money(self) -> None:
        """On file are the balance, for the next start, and the rounds it comes from, for the report."""
        money, bankroll = self.money, self.config.betting.bankroll
        kept = {"balance": money.balance, "bankroll": bankroll, "last": money.counted}
        text = json.dumps(kept | {"right_first": self.session.right_first})
        if text != self._kept and self._balance_trouble != _BALANCE_HELD:
            self._kept = text
            self._save(
                "The balance could not be saved", lambda: paths.replace_file(paths.bankroll_file(), text)
            )
        if (played := money.played) != self._noted:
            self._noted = played
            self._with_files("The rounds could not be saved", lambda: self._diary.write(played))

    def refresh_soon(self) -> None:
        """Once, after everything that is happening right now."""
        if not self._due:
            self._due = True
            QTimer.singleShot(0, self, self._refresh)

    def _refresh(self) -> None:
        self._due = False
        if self._closed:
            return
        self._state_shown = state = self._state()
        self.panel.render(state)
        self.pad.render(state)
        self.voice.follow(state)
        if self.report is not None and self.report.isVisible():
            self._fill_report()
        if self.review is not None and self.review.isVisible():
            self._read_log()
        self.shown.emit(state)

    def _state(self) -> PanelState:
        session, brain = self.session, self.brain
        self._version += 1
        mine = session.active_hand
        queries = session.queries()
        for query in sorted(queries, key=lambda n: n != mine):  # the hand being played comes first
            brain.about_hand(queries[query])
        asked = {n: self._question(n, query.cards) for n, query in queries.items()}
        tested = {n: q for n, q in asked.items() if self.config.ui.test_me and q not in self._on_show}
        hands = session.hand_views(
            self._advice,
            lambda query: brain.about_hand(query) is None,
            {n: self.quiz.said(q) for n, q in tested.items()},
        )
        if self.config.ui.test_me:
            self.quiz.judge(self._advice)
            hands = tuple(self._ask_first(hands))
        else:
            self._on_show = {q for n, q in asked.items() if hands[n].advice or q in self._on_show}
        edge, edge_pending, bet = self._next_round()
        questions = session.questions()
        self._status = level, status = self._find_status()
        active = hands[mine].advice if hands else None
        return PanelState(
            version=self._version,
            mode=self.mode,
            level=level,
            status=status,
            paused=self._paused,
            target=session.target,
            hands=hands,
            active_hand=mine,
            dealer=session.dealer_cards,
            others=session.other_cards,
            next_card=self._next_card(),
            cards_seen=session.cards_seen,
            cards_left=sum(session.unseen),
            running_count=session.running_count,
            true_count=session.true_count,
            edge=edge,
            edge_pending=edge_pending,
            bet=bet,
            question=questions[0] if questions else None,
            questions_waiting=max(0, len(questions) - 1),
            doubted=tuple(
                card.card_id
                for question in questions
                if isinstance(question, TotalQuestion) and not question.past
                for card in question.cards
            ),
            advice_source=active.source if active else "engine",
            decisions_logged=self._logged - self._unwritten[0],
            ev_lost=self._lost - self._unwritten[1],
            can_undo=session.can_undo,
            added=session.typed_cards[-_LISTED:],
            past=session.past_rounds(),
            round_done=session.round_done,
            shoe=session.shoe,
            shuffle_now=self._should_shuffle(),
            balance=self.money.balance,
            stake=self.money.stake,
            last_round=self.money.last,
            test_me=self.config.ui.test_me,
            score=self.quiz.score,
            compact=self.config.ui.compact,
            voice=self.config.ui.voice if self.voice.possible else None,
        )

    def _ask_first(self, hands: Sequence[HandView]) -> Iterator[HandView]:
        """Hold the advice back until the user has said what they would do."""
        questions = [
            self._question(n, [LABEL_TO_VALUE[c.label] for c in hand.cards]) for n, hand in enumerate(hands)
        ]
        halves = frozenset().union(*(asked.cards for asked in questions if len(asked.cards) == 1))
        for asked, hand in zip(questions, hands, strict=True):
            if hand.status == "waiting":
                yield replace(hand, guess=self.quiz.split(asked, halves))
            else:
                known = asked in self._on_show or self.quiz.said(asked) is not None
                hidden = hand.status == "playing" and not known
                yield replace(hand, hidden=hidden, guess=self.quiz.guess(asked))

    def _should_shuffle(self) -> bool:
        """Alone at a shoe that has turned against the player, between two rounds."""
        betting, session = self.config.betting, self.session
        return (
            betting.advise_shuffle
            and (not session.cards_on_table or session.round_done)  # typed cards stay until the next one
            and session.alone
            and session.cards_seen > 0
            and session.true_count < betting.shuffle_below
        )

    def _advice(self, query: HandQuery) -> Advice | None:
        answer = self.brain.about_hand(query)
        return answer if isinstance(answer, Advice) else None

    def _next_round(self) -> tuple[EdgeEstimate | None, bool, BetAdvice | None]:
        """The edge, whether it is still the one from before the last card, and the bet that goes with it."""
        answer = self.brain.about_next_round(self.session.unseen)
        if answer is not None:
            self._edge = answer if isinstance(answer, EdgeEstimate) else None
        bet = self._bet()
        if bet is not None and not self.session.cards_on_table:  # a bet is put down before the first card
            self.money.offer(bet.stake, self._edge)
        return self._edge, answer is None, bet

    def _bet(self) -> BetAdvice | None:
        """For the next round, by the newest edge there is and by what the balance is now."""
        if self._edge is None:
            return None
        betting = replace(self.config.betting, bankroll=max(0.0, self.money.balance))
        return engine.suggest_bet(self._edge, betting)

    def _offer_the_next_bet(self) -> None:
        """The table is about to be cleared, and the next cards may be dealt in the same breath. Then the bet for
        them is the one that goes with what is known right now."""
        self._count_money()
        answer = self.brain.about_next_round(self.session.unseen)
        if isinstance(answer, EdgeEstimate):
            self._edge = answer
        if (bet := self._bet()) is not None:
            self.money.offer(bet.stake, self._edge)

    def _next_card(self) -> tuple[float, ...]:
        """The exact chance of every value, given all that is known."""
        try:
            return engine.next_card_odds(self.session.unseen, self.session.checked_upcard, self.config.rules)
        except ValueError:  # the shoe is empty
            return ()

    def _find_status(self) -> tuple[Level, str]:
        """The one message that matters most now."""
        now = time.monotonic()
        if self._notice is not None and (now > self._notice.until or not self._notice.is_true()):
            self._notice = None
        watching = self.mode is Mode.SCREEN and not self._paused
        if watching and self._trouble:
            return Level.ERROR, self._trouble
        if not self.brain.ready:
            if self._notice is not None:  # nobody sees it yet
                self._notice = self._notice.from_now_on(now)
            return Level.BUSY, "Getting the maths ready. The first start takes a little longer."
        if self._notice is not None:
            return self._notice.level, self._notice.text
        for query in self.session.queries().values():
            answer = self.brain.about_hand(query)
            if isinstance(answer, Refusal):
                return Level.WARN, answer.reason
        if waiting := self._unwritten[0]:
            what = "A decision" if waiting == 1 else f"{waiting} decisions"
            return Level.WARN, f"{what} cannot be saved for now. Is the disk full? I will go on trying."
        if watching and self._covering:
            if self.panel in self._covering and not self.panel.small:
                cure = "Move it, or make it small with the arrow at its top."
                return Level.WARN, f"The panel covers part of the table. {cure}"
            return Level.WARN, "One of my windows covers part of the table. Please move it aside."
        if watching and (hiding := self._hiding):
            if self.panel in hiding and not self.panel.small:
                cure = "Move it, or make it small with the arrow at its top."
                return Level.WARN, f"The panel may hide cards of other players. {cure}"
            return Level.WARN, "One of my windows may hide cards of other players. Please move it aside."
        if doubt := self.session.rules_doubt():
            return Level.WARN, doubt
        if complaint := _SETTINGS_HELD if self._settings_held else self._balance_trouble:
            return Level.WARN, complaint
        if self._teacher is not None:
            return Level.OK, "Retraining card recognition. You can go on playing."
        if watching and self._empty_since is not None and now - self._empty_since > _LONG_EMPTY:
            return (
                Level.OK,
                "No cards for a while. If there are cards on the table, choose it again in the menu.",
            )
        return Level.OK, ""


def on_screen(window: QWidget) -> Rect:
    """Where a window is, in the units in which the screen is captured."""
    ratio, origin = units_captured(window.devicePixelRatioF()), window.screen().geometry().topLeft()
    frame = window.frameGeometry()
    left = origin.x() + (frame.x() - origin.x()) * ratio
    top = origin.y() + (frame.y() - origin.y()) * ratio
    return Rect(int(left), int(top), ceil(frame.width() * ratio) + 1, ceil(frame.height() * ratio) + 1)


def _as_png(window: QWidget) -> bytes:
    """What it looks like."""
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    window.grab().save(buffer, "PNG")
    return buffer.data().data()


def _screens() -> Iterator[str]:
    for n, screen in enumerate(QApplication.screens(), 1):
        place, times = screen.geometry(), screen.devicePixelRatio()
        size = f"{place.width()} x {place.height()} at {place.x()}, {place.y()}"
        yield f"Screen {n}: {size}, everything {times:g} times as large"


def _share_covered(table: Calibration, place: Rect) -> float:
    """How much of the dealer's or of my area, whichever is more."""
    shares, region = [], table.region
    for zone in (table.dealer_zone, table.player_zone):
        left, right = region.x + zone[0] * region.w, region.x + zone[2] * region.w
        top, bottom = region.y + zone[1] * region.h, region.y + zone[3] * region.h
        wide, high = (
            min(right, place.right) - max(left, place.x),
            min(bottom, place.bottom) - max(top, place.y),
        )
        shares.append(max(0.0, wide) * max(0.0, high) / ((right - left) * (bottom - top)))
    return max(shares)


def _hides_a_seat(table: Calibration, row: tuple[float, float], place: Rect) -> bool:
    """Is it beside my area, at a height where others have had cards? There may be one more of them under it."""
    region, (top, bottom) = table.region, row
    high = min(region.y + bottom * region.h, place.bottom) - max(region.y + top * region.h, place.y)
    if high < 0.5 * (bottom - top) * region.h:
        return False
    for left, right in ((0.0, table.player_zone[0]), (table.player_zone[2], 1.0)):
        wide = min(region.x + right * region.w, place.right) - max(region.x + left * region.w, place.x)
        if wide > _COVERS * region.w:
            return True
    return False


def _goes_on(event: TableEvent) -> bool:
    """Something that comes after my move, whichever it was. A neighbour may have been dealt his card before it."""
    return isinstance(event, NewRound | ShuffleSeen) or (
        isinstance(event, CardSeen) and event.zone is not Zone.OTHER
    )


def _doubtful(event: TableEvent) -> bool:
    return isinstance(event, ShuffleSeen) and event.needs_confirmation

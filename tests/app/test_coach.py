"""The coach: commands, sightings and answers in, complete panel states and files out.

The eyes are a stand-in that writes down what it is told. The brain is the real one with the real engine, but its
questions are answered on this thread, so that a test does not have to wait for processes to start.
"""

import inspect
import json
import sqlite3
import time
import zipfile
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QObject, QPoint, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QPlainTextEdit, QWidget

from blackjack_coach import engine, paths
from blackjack_coach.app import brain as brain_module
from blackjack_coach.app import coach as coach_module
from blackjack_coach.app.coach import Coach, Retrain, on_screen
from blackjack_coach.app.eyes import Sighting, Snapshot
from blackjack_coach.app.voice import Voice
from blackjack_coach.app.workers import Refusal
from blackjack_coach.config import (
    AppConfig,
    BettingConfig,
    LearningConfig,
    UiConfig,
    VisionConfig,
    load,
    save,
)
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    AnswerMove,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    AppCommand,
    Calibration,
    CardQuestion,
    CardRelabelled,
    CardSeen,
    CorrectCard,
    CountCard,
    ForgetDecisions,
    Guess,
    HandQuery,
    HandsLayout,
    HandTotal,
    LastRound,
    LeaveTotal,
    Level,
    Mode,
    MoveView,
    NewRound,
    NextHand,
    PanelState,
    PickHand,
    PlayedRound,
    Rect,
    ReportAction,
    ReportState,
    ReviewState,
    RoundGoesOn,
    RoundQuestion,
    Rules,
    SameCardQuestion,
    SayMove,
    SetTarget,
    Shuffle,
    ShuffleQuestion,
    ShuffleSeen,
    StartNewRound,
    SurrenderRule,
    TotalQuestion,
    Undo,
    Zone,
    full_shoe,
)
from blackjack_coach.learning import CorrectionStore, decision_log
from blackjack_coach.ui import SettingsDialog
from blackjack_coach.vision.memory import TableLook
from blackjack_coach.vision.rows import look_at

from ..ui.inspection import key
from .test_session import AT_ONCE, BIT_BY_BIT, a_window_passes

TABLE = Calibration(Rect(1000, 300, 700, 500), (0.0, 0.0, 1.0, 0.4), (0.0, 0.5, 1.0, 1.0))
ELSEWHERE = replace(TABLE, region=Rect(1000, 350, 700, 500))


class SameThread(QObject):
    """A ``Worker`` that answers in this process, a moment later."""

    answered = Signal(object, object)
    #: What it says instead of answering certain kinds of question.
    instead: dict = {}

    def __init__(self, name, parent=None, *, tries=2):
        super().__init__(parent)
        self._waiting = []

    def ask(self, question):
        if question not in self._waiting:
            self._waiting.append(question)
            QTimer.singleShot(0, self, self._answer)

    ask_instead = ask

    def _answer(self):
        question = self._waiting.pop(0)
        try:
            answer = self.instead.get(type(question)) or question.answer()
        except ValueError as problem:
            answer = Refusal(str(problem))
        self.answered.emit(question, answer)

    def close(self):
        self._waiting.clear()


class ToldEyes(QObject):
    """Sees what a test says and writes down what it is told."""

    saw = Signal(object)
    trouble = Signal(str)
    note = Signal(str)
    moved = Signal(object)
    in_view = Signal(int)

    def __init__(self):
        super().__init__()
        self.told, self.places = [], []
        self.shots = ()
        #: What the table looks like, and what was said about that at each start.
        self.look: TableLook | None = None
        self.looks: list[TableLook | None] = []

    def start(self, calibration, vision, *, just_chosen=False, look=None):
        self.told.append(("start", calibration, just_chosen))
        self.looks.append(look)
        self.look = None

    def stop(self, wait=0.0):
        self.told.append(("stop",))

    def pause(self, paused):
        self.told.append(("pause", paused))

    def teach_shuffle(self, t):
        self.told.append(("shuffle",))

    def settle(self, card_id, label):
        self.told.append(("settle", card_id, label))

    def reload_model(self):
        self.told.append(("reload",))

    def cover(self, places):
        self.places = list(places)

    def words(self):
        """What it was told since the last time."""
        told, self.told = [entry[0] for entry in self.told], []
        return told


class Player:
    """Drives a coach and keeps the panel states it shows."""

    def __init__(self, qtbot, coach: Coach) -> None:
        self.qtbot, self.coach, self.eyes = qtbot, coach, coach.eyes
        self.states: list[PanelState] = []
        coach.shown.connect(self.states.append)

    def do(self, *commands) -> PanelState:
        """All of these at once, then what the panel shows when everything has settled."""
        for command in commands:
            self.coach.handle(command)
        return self.settled()

    def sees(self, *events, first_look=False) -> PanelState:
        self.eyes.saw.emit(Sighting(tuple(events), first_look))
        return self.settled()

    def settled(self) -> PanelState:
        self.coach.refresh_soon()
        self.qtbot.waitUntil(self._complete, timeout=10_000)
        return self.states[-1]

    def _complete(self) -> bool:
        if not self.states or self.coach._due:
            return False
        last = self.states[-1]
        return self.coach.brain.ready and not last.edge_pending and not any(h.pending for h in last.hands)

    def files_written(self) -> None:
        self.coach._files.submit(lambda: None).result(5)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def play(qtbot, home, monkeypatch):
    """Starts a coach: ``play(config, mode, choose_table=...)`` gives a Player."""
    monkeypatch.setattr(brain_module, "Worker", SameThread)
    monkeypatch.setattr(coach_module, "Worker", SameThread)
    monkeypatch.setattr(SameThread, "instead", {})
    patience = QApplication.doubleClickInterval()
    QApplication.setDoubleClickInterval(0)  # a test says one thing after the other faster than anybody clicks
    coaches = []

    def start(config=AppConfig(), mode=None, choose_table=lambda panel: None, **more):  # noqa: B008
        # A question nobody answers would wait for ever: unless a test says otherwise, it is closed unanswered.
        more.setdefault("ask_amount", lambda *_: None)
        more.setdefault("ask_yes", lambda *_: False)
        more.setdefault("ask_text", lambda *_: None)
        coach = Coach(config, eyes=ToldEyes(), choose_table=choose_table, **more)
        coaches.append(coach)
        player = Player(qtbot, coach)
        coach.start(mode)
        player.settled()
        player.eyes.words()
        return player

    yield start
    for coach in coaches:
        coach.close()
    QApplication.setDoubleClickInterval(patience)


@pytest.fixture
def watching(play):
    return play(AppConfig(vision=VisionConfig(calibration=TABLE)), Mode.SCREEN)


def seen(card_id, label, zone=Zone.PLAYER, **more) -> CardSeen:
    return CardSeen(card_id, label, zone, float(card_id), **more)


def without(*values: int, decks: int = 8) -> tuple[int, ...]:
    counts = list(full_shoe(decks))
    for value in values:
        counts[value - 1] -= 1
    return tuple(counts)


# -- typing cards in ---------------------------------------------------------------------------------


def test_typed_cards_get_the_engines_advice(play):
    player = play()
    assert player.coach.panel.isVisible() and player.coach.pad.isVisible()
    state = player.do(AddCard(10), AddCard(7), AddCard(6))
    (hand,) = state.hands
    assert [c.label for c in hand.cards] == ["10", "6"] and [c.label for c in state.dealer] == ["7"]
    expected = engine.advise(HandQuery((10, 6), 7, without(10, 7, 6)), Rules())
    assert hand.advice.evs == expected.evs and hand.advice.best is Action.HIT
    assert state.next_card == pytest.approx(expected.next_card, abs=1e-12)
    assert (state.cards_seen, state.cards_left, state.running_count) == (3, 413, 0)
    assert state.edge == replace(
        engine.next_round_edge(without(10, 7, 6), Rules()), compute_ms=state.edge.compute_ms
    )
    assert state.bet.sit_out and state.bet.stake == 0


def test_several_things_at_once_make_one_new_state_and_versions_only_grow(play):
    player = play()
    before = len(player.states)
    for value in (10, 7, 6):
        player.coach.handle(AddCard(value))
    assert len(player.states) == before
    QApplication.processEvents()
    first = player.states[before]
    assert first.cards_seen == 3
    player.do(AddCard(2), Undo())
    versions = [s.version for s in player.states]
    assert versions == sorted(set(versions))


def test_the_window_shows_a_hand_before_its_advice_is_there(play):
    player = play()
    player.do(AddCard(10), AddCard(7))
    before = len(player.states)
    player.do(AddCard(6))
    first, last = player.states[before], player.states[-1]
    assert first.hands[0].pending and first.hands[0].advice is None and first.edge_pending
    assert last.hands[0].advice is not None and not last.edge_pending
    assert first.edge is not None  # the old one, marked as pending, rather than nothing


def test_undo_goes_back_to_the_very_same_numbers(play):
    player = play()
    before = player.do(AddCard(10), AddCard(7), AddCard(6))
    player.do(AddCard(5))
    after = player.do(Undo())
    assert after.hands == before.hands and after.next_card == before.next_card
    assert after.cards_seen == before.cards_seen and after.edge.edge == before.edge.edge


# -- decisions ---------------------------------------------------------------------------------------


def decisions(home) -> list[sqlite3.Row]:
    connection = sqlite3.connect(paths.decision_log())
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute("SELECT * FROM decisions ORDER BY id").fetchall()
    finally:
        connection.close()


def test_a_finished_round_is_priced_and_written_down(play, home):
    player = play()
    # 16 against a 6, and hitting it, which is a mistake.
    state = player.do(AddCard(10), AddCard(6), AddCard(6), ReportAction(Action.HIT), AddCard(4))
    assert state.decisions_logged == 0
    state = player.do(ReportAction(Action.STAND), StartNewRound())
    evs = engine.advise(HandQuery((10, 6), 6, without(10, 6, 6)), Rules()).evs
    loss = evs[Action.STAND] - evs[Action.HIT]
    assert state.decisions_logged == 2 and state.ev_lost == pytest.approx(loss)
    player.coach.close()
    hit, stand = decisions(home)
    assert (hit["situation"], hit["best"], hit["chosen"]) == ("hard 16", "stand", "hit")
    assert hit["ev_loss"] == pytest.approx(loss) and stand["ev_loss"] == 0


def test_a_round_that_is_set_right_afterwards_is_logged_again(play, home):
    player = play()
    player.do(AddCard(6), AddCard(6), AddCard(5))  # 11 against a 6, and the panel says to double
    state = player.do(AddCard(9), AddCard(10, Zone.DEALER), AddCard(7, Zone.DEALER), StartNewRound())
    assert state.decisions_logged == 1 and state.ev_lost == 0
    assert state.last_round.assumed is Action.DOUBLE
    assert state.past[0].moves == (MoveView(0, Action.DOUBLE, Action.HIT, assumed=True),)
    state = player.do(SayMove(1, 0, Action.HIT))
    assert state.decisions_logged == 2 and state.ev_lost > 0.25
    assert state.last_round.assumed is None
    player.coach.close()
    assert [(row["cards"], row["chosen"], row["chosen_from"]) for row in decisions(home)] == [
        ("6,5", "hit", "reported"),
        ("6,5,9", "stand", "inferred"),
    ]


def test_decisions_are_not_kept_if_the_user_does_not_want_it(play, home):
    player = play(AppConfig(learning=LearningConfig(log_decisions=False)))
    state = player.do(
        AddCard(10), AddCard(6), AddCard(6), ReportAction(Action.HIT), AddCard(4), StartNewRound()
    )
    assert state.decisions_logged == 0
    player.coach.close()
    assert not paths.decision_log().exists()


def test_decisions_that_cannot_be_saved_are_not_counted_as_logged(play, home, monkeypatch):
    monkeypatch.setattr(decision_log, "RETRY_S", 0.05)
    full = [True]
    save = decision_log._LogFile.save

    def fail(self, rows):
        if full:
            raise sqlite3.OperationalError("database or disk is full")
        save(self, rows)

    monkeypatch.setattr(decision_log._LogFile, "save", fail)
    player = play()
    player.do(AddCard(10), AddCard(6), AddCard(6), ReportAction(Action.HIT), AddCard(4), StartNewRound())
    player.qtbot.waitUntil(lambda: player.do().level is Level.WARN, timeout=5000)
    state = player.do()
    assert (state.decisions_logged, state.ev_lost) == (0, 0.0)
    assert state.status == "2 decisions cannot be saved for now. Is the disk full? I will go on trying."
    full.clear()
    player.qtbot.waitUntil(lambda: player.do().decisions_logged == 2, timeout=5000)
    state = player.do()
    assert state.ev_lost > 0.25 and state.level is Level.OK
    player.coach.close()
    assert len(decisions(home)) == 2


def test_undoing_the_end_of_a_round_does_not_log_it_twice(play):
    player = play()
    player.do(AddCard(10), AddCard(6), AddCard(6), ReportAction(Action.STAND), StartNewRound())
    state = player.do(Undo(), StartNewRound())
    assert state.decisions_logged == 1


# -- changing between typing and watching ------------------------------------------------------------


def test_the_order_of_split_hands_is_still_known_after_a_restart(play):
    player = play()
    player.do(AddCard(8), AddCard(6), AddCard(8), ReportAction(Action.SPLIT), NextHand(), AddCard(3))
    player.coach.close()

    again = play()
    state = again.do(AddCard(8), AddCard(6), AddCard(8), ReportAction(Action.SPLIT))
    assert state.active_hand == 1


def test_watching_starts_with_the_table_chosen_last_time(play):
    player = play(AppConfig(vision=VisionConfig(calibration=TABLE)))
    state = player.do(AppCommand.MODE_SCREEN)
    assert ("start", TABLE, False) in player.eyes.told, "something else may lie there today"
    assert state.mode is Mode.SCREEN and not player.coach.pad.isVisible()
    state = player.do(AppCommand.MODE_MANUAL)
    assert player.eyes.told[-1] == ("stop",)
    assert state.mode is Mode.MANUAL and player.coach.pad.isVisible()
    player.files_written()
    assert load(paths.config_file()).ui.start_mode is Mode.MANUAL


def test_the_mode_used_last_is_the_mode_at_the_next_start(play):
    player = play(AppConfig(vision=VisionConfig(calibration=TABLE)))
    player.do(AppCommand.MODE_SCREEN)
    player.files_written()
    again = play(load(paths.config_file()))
    assert again.states[-1].mode is Mode.SCREEN


def test_without_a_table_the_user_chooses_one(play):
    asked = []
    player = play(choose_table=lambda panel: asked.append(panel) or TABLE)
    state = player.do(AppCommand.MODE_SCREEN)
    assert asked == [player.coach.panel]
    assert state.mode is Mode.SCREEN and player.eyes.told == [("pause", True), ("start", TABLE, True)]
    player.files_written()
    assert load(paths.config_file()).vision.calibration == TABLE


def test_choosing_no_table_changes_nothing(play):
    player = play()
    state = player.do(AppCommand.MODE_SCREEN)
    assert state.mode is Mode.MANUAL and player.eyes.told == [("pause", True), ("pause", False)]
    watching = play(AppConfig(vision=VisionConfig(calibration=TABLE)), Mode.SCREEN)
    state = watching.do(AppCommand.CALIBRATE)
    assert state.mode is Mode.SCREEN
    assert watching.eyes.told == [("pause", True), ("pause", False)], "what the eyes know about it stays"
    watching.do(AppCommand.TOGGLE_PAUSE, AppCommand.CALIBRATE)
    assert watching.eyes.told[-1] == ("pause", True), "it was paused before"


def test_the_table_is_remembered_where_it_was_moved_to(watching):
    there = replace(TABLE.region, x=TABLE.region.x + 300, y=TABLE.region.y + 40)
    watching.eyes.moved.emit(there)
    state = watching.do()
    assert state.status == "The table has moved. I am following it."
    table = replace(TABLE, region=there)
    watching.files_written()
    assert load(paths.config_file()).vision.calibration == table
    assert "start" not in watching.eyes.words(), "the eyes have followed it already"
    watching.do(AppCommand.MODE_MANUAL, AppCommand.MODE_SCREEN)
    assert ("start", table, False) in watching.eyes.told


def a_look(brightness: int = 90, region: Rect = TABLE.region) -> TableLook:
    picture = np.full((region.h, region.w, 3), brightness, np.uint8)
    known = np.ones(picture.shape[:2], bool)
    known[:20] = False
    return TableLook(picture, known)


def same_look(one: TableLook | None, other: TableLook) -> bool:
    return (
        one is not None
        and np.array_equal(one.picture, other.picture)
        and np.array_equal(one.known, other.known)
    )


def test_the_table_is_remembered_in_the_size_it_has_now(watching):
    """The zoom of the browser was changed."""
    there = Rect(200, 100, 875, 625)
    watching.eyes.moved.emit(there)
    assert watching.settled().status == "The table has moved. I am following it."
    watching.files_written()
    assert load(paths.config_file()).vision.calibration == replace(TABLE, region=there)


def test_what_the_table_looks_like_is_known_on_the_next_day(play, watching):
    """So that it is found again wherever it is by then, and nothing else is taken for it."""
    assert watching.eyes.looks == [None]
    watching.eyes.look = a_look()
    watching.coach.close()
    again = play(load(paths.config_file()))
    assert same_look(again.eyes.looks[0], a_look())


def test_what_the_table_looks_like_is_written_down_during_the_game(watching, monkeypatch):
    """The computer may go off. But as long as it changes every moment, once a minute is enough."""
    now = [1000.0]
    monkeypatch.setattr(coach_module.time, "monotonic", lambda: now[0])

    def written() -> int | None:
        watching.coach._tick()
        watching.files_written()
        file = paths.table_file()
        return int(TableLook.from_png(file.read_bytes()).picture[50, 50, 0]) if file.exists() else None

    assert written() is None
    watching.eyes.look = a_look(91)
    assert written() == 91
    watching.eyes.look = a_look(92)
    now[0] += 30
    assert written() == 91
    now[0] += 31
    assert written() == 92


def test_the_look_of_the_table_is_still_known_after_typing_cards_for_a_while(watching):
    watching.eyes.look = a_look()
    watching.do(AppCommand.MODE_MANUAL, AppCommand.MODE_SCREEN)
    assert same_look(watching.eyes.looks[-1], a_look())


def test_a_table_that_was_chosen_anew_has_no_look_yet(play):
    """Else it would be looked for with its old look, and the new boxes would be undone."""
    player = play(
        AppConfig(vision=VisionConfig(calibration=TABLE)), Mode.SCREEN, choose_table=lambda panel: ELSEWHERE
    )
    player.eyes.look = a_look()
    player.coach._tick()
    player.files_written()
    assert paths.table_file().exists()
    player.do(AppCommand.CALIBRATE)
    player.coach._tick()
    player.files_written()
    assert player.eyes.looks[-1] is None and not paths.table_file().exists()


def test_a_damaged_picture_of_the_table_does_not_matter(play, home):
    paths.table_file().write_bytes(b"no picture")
    player = play(AppConfig(vision=VisionConfig(calibration=TABLE)), Mode.SCREEN)
    assert player.eyes.looks == [None]


def test_a_damaged_file_is_named(watching):
    watching.eyes.note.emit("ranks-3.npz is damaged.")
    state = watching.do()
    assert (state.level, state.status) == (Level.WARN, "ranks-3.npz is damaged.")


def test_commands_wait_while_a_table_is_being_chosen(play):
    def impatient(panel):
        player.coach.handle(AppCommand.CALIBRATE)
        player.coach.handle(AppCommand.MODE_SCREEN)
        return TABLE

    player = play(choose_table=impatient)
    player.do(AppCommand.CALIBRATE)
    assert player.eyes.words() == ["pause", "start"]


def test_cards_typed_before_watching_are_not_counted_again(play):
    player = play(AppConfig(vision=VisionConfig(calibration=TABLE)))
    player.do(AddCard(5), AddCard(5), StartNewRound(), AddCard(10), AddCard(7), AddCard(6))
    player.do(AppCommand.MODE_SCREEN)
    state = player.sees(seen(1, "K"), seen(2, "6", joins=1), seen(3, "7", Zone.DEALER), first_look=True)
    assert state.cards_seen == 5
    assert [c.label for c in state.hands[0].cards] == ["K", "6"]
    state = player.sees(NewRound(9.0), seen(4, "2"))
    assert state.cards_seen == 6 and [c.label for c in state.hands[0].cards] == ["2"]


def test_late_sightings_do_not_reach_typed_cards(play, watching):
    state = watching.do(AppCommand.MODE_MANUAL)
    assert watching.sees(seen(1, "K")).cards_seen == state.cards_seen == 0


def test_a_pause(watching):
    assert watching.do(AppCommand.TOGGLE_PAUSE).paused
    assert not watching.do(AppCommand.TOGGLE_PAUSE).paused
    assert watching.eyes.told == [("pause", True), ("pause", False)]
    watching.do(AppCommand.TOGGLE_PAUSE)
    assert not watching.do(AppCommand.MODE_SCREEN).paused
    watching.do(AppCommand.TOGGLE_PAUSE)
    assert not watching.do(AppCommand.MODE_MANUAL).paused


# -- corrections -------------------------------------------------------------------------------------

PATCH = np.zeros((32, 24), np.uint8)
PATCH[4:28, 10:14] = 255


def corrections() -> list[dict]:
    file = paths.corrections_dir() / "index.jsonl"
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def test_an_answer_to_a_question_is_kept_with_the_picture(watching):
    unsure = seen(
        1, "7", needs_confirmation=True, confidence=0.6, candidates=(("7", 0.6), ("A", 0.4)), patch=PATCH
    )
    state = watching.sees(unsure)
    assert isinstance(state.question, CardQuestion) and state.question.guess == "7"
    state = watching.do(CorrectCard(1, "A"))
    assert state.question is None and state.hands[0].cards[0].label == "A"
    watching.files_written()
    patches, labels = CorrectionStore(paths.corrections_dir()).load()
    assert len(patches) == len(labels) == 1
    assert '"asked"' in str([json.dumps(c) for c in corrections()])


def test_a_card_corrected_without_being_asked_is_kept_as_such(watching):
    watching.sees(seen(1, "7", patch=PATCH))
    watching.do(CorrectCard(1, None))
    watching.files_written()
    text = str([json.dumps(c) for c in corrections()])
    assert '"fixed"' in text and '"junk"' in text


def test_typed_cards_and_unwanted_corrections_are_not_kept(play):
    player = play()
    state = player.do(AddCard(7))
    player.do(CorrectCard(state.hands[0].cards[0].card_id, "8"))
    config = AppConfig(
        vision=VisionConfig(calibration=TABLE), learning=LearningConfig(save_corrections=False)
    )
    other = play(config, Mode.SCREEN)
    other.sees(seen(1, "7", patch=PATCH))
    other.do(CorrectCard(1, "8"))
    for each in (player, other):
        each.files_written()
    assert corrections() == []


def test_a_correction_of_a_card_that_is_gone_is_harmless(watching):
    """A click can arrive just after the card was taken back."""
    before = watching.sees(seen(1, "7", patch=PATCH))
    after = watching.do(CorrectCard(99, "8"))
    assert after.hands == before.hands


def test_what_i_call_a_card_is_told_to_those_who_watch_the_table(watching):
    """Or else the next total that the table prints would be compared with what they have read."""
    state = watching.sees(seen(1, "7"), seen(2, "5", Zone.DEALER))
    watching.do(CorrectCard(1, "8"), CorrectCard(2, None))
    assert watching.eyes.told == [("settle", 1, "8"), ("settle", 2, None)]
    state = watching.do(AddCard(5, Zone.PLAYER))
    watching.do(CorrectCard(state.hands[0].cards[1].card_id, "6"), CorrectCard(99, "4"))
    assert len(watching.eyes.told) == 2  # they know nothing of a typed card


def test_it_is_said_when_a_total_has_put_a_card_right(watching):
    watching.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5"))
    state = watching.sees(CardRelabelled(3, "3", total="13"), HandTotal((1, 3), "13"))
    assert state.status == "The table says 13, so the 5 is a 3."
    assert [c.label for c in state.hands[0].cards] == ["10", "3"]


@pytest.mark.parametrize("command", [Undo(), CorrectCard(3, "6"), CorrectCard(3, None)])
def test_it_is_said_no_longer_when_i_have_changed_that_card(watching, command):
    watching.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5"))
    state = watching.sees(CardRelabelled(3, "3", total="13"), HandTotal((1, 3), "13"))
    assert "so the 5 is a 3" in state.status
    assert "so the 5 is a 3" not in watching.do(command).status


def test_nothing_is_said_when_a_total_agrees(watching):
    watching.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5", needs_confirmation=True))
    state = watching.sees(CardRelabelled(3, "5", total="15"), HandTotal((1, 3), "15"))
    assert "table says" not in state.status and state.question is None


def test_a_total_that_does_not_fit_is_asked_about(watching):
    watching.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "2"))
    state = watching.sees(HandTotal((1, 3), "17"))
    assert isinstance(state.question, TotalQuestion)
    state = watching.do(LeaveTotal(1))
    assert state.question is None


def test_a_total_that_does_not_fit_is_said_whatever_else_is_asked(watching):
    watching.sees(seen(1, "9"), ShuffleSeen(2.0, needs_confirmation=True, reason="Something moves."))
    state = watching.sees(seen(2, "9", Zone.DEALER), seen(3, "2", joins=1), HandTotal((1, 3), "17"))
    mine = {card.card_id for card in state.hands[0].cards}
    assert set(state.doubted) == mine and state.questions_waiting == 1
    state = watching.do(LeaveTotal(state.hands[0].cards[0].card_id))
    assert state.doubted == () and isinstance(state.question, ShuffleQuestion)


def test_a_full_disk_is_reported_and_the_game_goes_on(watching, monkeypatch):
    def full(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr(CorrectionStore, "add", full)
    watching.sees(seen(1, "7", patch=PATCH))
    watching.do(CorrectCard(1, "8"))
    watching.files_written()
    watching.qtbot.waitUntil(lambda: watching.states[-1].level is Level.WARN, timeout=3000)
    assert "No space left" in watching.states[-1].status
    assert watching.sees(seen(2, "9", joins=1)).cards_seen == 2


# -- shuffles ----------------------------------------------------------------------------------------


def test_the_shuffle_button_teaches_what_a_shuffle_looks_like(watching):
    watching.sees(seen(1, "K"))
    state = watching.do(Shuffle())
    assert watching.eyes.words() == ["shuffle"] and state.cards_seen == 0


def test_only_a_shuffle_that_was_seen_teaches_what_one_looks_like(watching):
    watching.sees(seen(1, "K"), ShuffleSeen(2.0, needs_confirmation=True, reason="Something moves."))
    assert watching.settled().question.reason == "Something moves."
    state = watching.do(AnswerShuffle(True))
    assert watching.eyes.words() == ["shuffle"] and state.question is None

    watching.sees(ShuffleSeen(3.0, needs_confirmation=True))
    watching.do(AnswerShuffle(False))
    assert watching.eyes.words() == []


def test_a_shuffle_that_only_the_count_tells_of_does_not_teach_what_one_looks_like(watching):
    for n in range(33):  # one more seven than there is in the shoe
        watching.eyes.saw.emit(Sighting((NewRound(0.0), seen(1 + n, "7"))))
    assert "7s" in watching.settled().question.reason
    state = watching.do(AnswerShuffle(True))
    assert watching.eyes.words() == [] and state.cards_seen == 1


# -- settings ----------------------------------------------------------------------------------------


def test_new_rules_count_at_once_and_the_cards_stay(play):
    player = play()
    before = player.do(AddCard(10), AddCard(7), AddCard(10))
    player.coach.apply(replace(player.coach.config, rules=Rules(decks=2, hit_soft_17=True)))
    after = player.settled()
    assert after.cards_seen == 3 and after.cards_left == 101
    expected = engine.advise(
        HandQuery((10, 10), 7, without(10, 7, 10, decks=2)), Rules(decks=2, hit_soft_17=True)
    )
    assert after.hands[0].advice.evs == expected.evs != before.hands[0].advice.evs
    assert after.edge.edge != before.edge.edge
    player.files_written()
    assert load(paths.config_file()).rules.decks == 2


def test_one_click_sets_up_the_trainers_table(play):
    player = play()
    player.do(AddCard(10), AddCard(7), AddCard(10))
    after = player.do(AppCommand.TRAINER_RULES)
    rules = player.coach.config.rules
    assert (rules.decks, rules.hit_soft_17, rules.surrender) == (6, True, SurrenderRule.LATE)
    assert after.cards_seen == 3 and after.cards_left == 6 * 52 - 3
    assert after.status == "Set up for blackjacktrainer.fyi: 6 decks, dealer hits soft 17, late surrender."
    assert "surrender" in [action.value for action in after.hands[0].advice.evs]
    player.files_written()
    assert load(paths.config_file()).rules == rules
    assert load(paths.config_file()).betting.max_bet == 1000


def test_setting_up_asks_for_the_balance_and_then_for_the_table(play):
    asked, chosen = [], []

    def amount(panel, question, value):
        asked.append((question, value))
        return 2500.0

    player = play(ask_amount=amount, choose_table=lambda panel: chosen.append(True))
    after = player.do(AppCommand.TRAINER_RULES)
    assert asked == [("What is your balance at the table?", 10_000.0)]
    assert after.balance == 2500 and chosen == [True]


def test_a_table_that_is_chosen_already_is_not_asked_for_again(play):
    chosen = []
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    player = play(config, choose_table=lambda panel: chosen.append(True))
    player.do(AppCommand.TRAINER_RULES)
    assert chosen == [] and player.coach.config.vision.calibration == TABLE


@pytest.mark.parametrize(("answer", "decks"), [(True, 6), (False, 8)])
def test_on_a_new_computer_the_trainers_table_is_offered_once(play, answer, decks):
    asked = []

    def yes(panel, question):
        asked.append(question)
        return answer

    player = play(ask_yes=yes)
    player.coach.first_start()
    player.settled()
    player.files_written()
    assert len(asked) == 1 and "blackjacktrainer.fyi" in asked[0]
    assert player.coach.config.rules.decks == decks
    assert load(paths.config_file()).rules.decks == decks  # there are settings now, so it is not asked again


def test_the_panel_says_when_the_cards_do_not_fit_the_settings(play):
    player = play()
    mine = AddCard(10, Zone.PLAYER), AddCard(9, Zone.PLAYER)
    theirs = AddCard(6, Zone.DEALER), AddCard(1, Zone.DEALER), AddCard(5, Zone.DEALER)
    after = player.do(*mine, *theirs, StartNewRound())
    assert after.level is Level.WARN
    assert after.status == "Round 1: the dealer hit a soft 17. Your settings say the dealer stands on it."
    after = player.do(AppCommand.TRAINER_RULES)
    assert "soft 17." not in after.status  # its table hits a soft 17


def bad_shoe(rounds=3):
    """Rounds in which only tens are dealt, to me alone: the true count falls below -1."""
    cards = (
        AddCard(10, Zone.PLAYER),
        AddCard(10, Zone.DEALER),
        AddCard(10, Zone.PLAYER),
        AddCard(10, Zone.DEALER),
    )
    return [command for _ in range(rounds) for command in (*cards, StartNewRound())]


def test_alone_at_a_bad_shoe_the_panel_says_to_shuffle(play):
    player = play()
    assert not player.do(*bad_shoe(1)).shuffle_now  # not bad enough yet
    state = player.do(*bad_shoe(2))
    assert state.true_count < -1 and state.shuffle_now
    assert player.coach.panel.band.word.text() == "Shuffle"
    assert not player.do(Shuffle()).shuffle_now


def test_nor_does_it_wait_for_new_round(play):
    """Typed cards stay on the table until the next one, which starts the next round."""
    player = play()
    state = player.do(*bad_shoe(3)[:-1])
    assert state.round_done and state.true_count < -1 and state.shuffle_now
    assert player.coach.panel.band.word.text() == "Shuffle"


def test_not_with_others_at_the_table(play):
    player = play()
    state = player.do(*bad_shoe(2), AddCard(10, Zone.OTHER), *bad_shoe(1))
    assert state.true_count < -1 and not state.shuffle_now


def test_nor_when_it_is_not_wanted(play):
    player = play(AppConfig(betting=BettingConfig(advise_shuffle=False)))
    assert not player.do(*bad_shoe()).shuffle_now


def test_other_ways_of_watching_start_it_anew(watching):
    config = watching.coach.config
    watching.coach.apply(replace(config, vision=replace(config.vision, fps=10.0)))
    assert watching.eyes.words() == ["start"]
    watching.coach.apply(replace(watching.coach.config, ui=UiConfig(opacity=0.5, start_mode=Mode.SCREEN)))
    assert watching.eyes.words() == []
    assert watching.coach.panel.windowOpacity() == pytest.approx(0.5, abs=0.01)


def test_the_settings_dialog(play, monkeypatch):
    class Dialog:
        def __init__(self, config, parent):
            self.config = config

        def result_config(self):
            player.coach.handle(AppCommand.SETTINGS)  # not a second one on top
            opened.append(self.config)
            return (
                replace(self.config, betting=replace(self.config.betting, bankroll=500.0)) if wanted else None
            )

    opened, wanted = [], False
    monkeypatch.setattr(coach_module, "SettingsDialog", Dialog)
    player = play()
    player.do(AppCommand.SETTINGS)
    assert len(opened) == 1 and player.coach.config.betting.bankroll == 10_000
    wanted = True
    player.do(AppCommand.SETTINGS)
    assert player.coach.config.betting.bankroll == 500


def test_the_windows_remember_their_places(play):
    player = play()
    player.coach.panel.moved.emit(120, 80)
    player.coach.pad.moved.emit(300, 90)
    player.files_written()
    ui = load(paths.config_file()).ui
    assert (ui.panel_pos, ui.pad_pos) == ((120, 80), (300, 90))


def test_the_small_panel_is_remembered_and_has_its_own_place(play, home):
    player = play(AppConfig(ui=UiConfig(panel_pos=(30, 20), pad_pos=(900, 20))))
    panel = player.coach.panel
    assert not player.settled().compact and panel.height() == 692
    assert player.do(AppCommand.COMPACT).compact
    assert panel.height() == 238 and panel.pos() == QPoint(30, 20)
    panel.move(400, 300)
    player.qtbot.waitUntil(lambda: player.coach.config.ui.compact_pos == (400, 300), timeout=3000)
    assert player.coach.config.ui.panel_pos == (30, 20)
    assert not player.do(AppCommand.COMPACT).compact
    assert panel.height() == 692 and panel.pos() == QPoint(30, 20)
    player.do(AppCommand.COMPACT)
    player.coach.close()
    ui = load(paths.config_file()).ui
    assert ui.compact and (ui.panel_pos, ui.compact_pos) == ((30, 20), (400, 300))


def test_the_app_starts_with_the_small_panel_if_it_was_left_so(play):
    player = play(AppConfig(ui=UiConfig(compact=True, compact_pos=(400, 300), panel_pos=(30, 20))))
    panel = player.coach.panel
    assert player.settled().compact
    assert (panel.height(), panel.pos()) == (238, QPoint(400, 300))
    player.do(AppCommand.COMPACT)
    assert (panel.height(), panel.pos()) == (692, QPoint(30, 20))


def test_the_settings_do_not_bring_the_other_panel_back(play, monkeypatch):
    class Dialog:
        def __init__(self, config, parent):
            self.config = config

        def result_config(self):
            return replace(self.config, ui=replace(self.config.ui, opacity=0.5))

    monkeypatch.setattr(coach_module, "SettingsDialog", Dialog)
    player = play(AppConfig(ui=UiConfig(compact=True, compact_pos=(400, 300))))
    player.do(AppCommand.SETTINGS)
    ui = player.coach.config.ui
    assert (ui.compact, ui.compact_pos, ui.opacity) == (True, (400, 300), 0.5)


# -- saying the move aloud ----------------------------------------------------------------------------


def test_the_move_is_said_aloud_once_that_is_switched_on(play):
    heard = []
    player = play(voice=Voice(lambda recording: heard.append(recording.stem)))
    assert player.do(AddCard(10), AddCard(7), AddCard(6)).voice is False
    assert player.coach.voice.wait(5) and heard == []
    assert player.do(AppCommand.VOICE).voice
    assert player.coach.voice.wait(5)
    assert heard[-1] == "hit" and set(heard) <= {"hello", "hit"}
    heard.clear()
    player.do(AddCard(4))
    assert player.coach.voice.wait(5) and heard == ["stand"]
    player.files_written()
    assert load(paths.config_file()).ui.voice
    assert not player.do(AppCommand.VOICE, StartNewRound(), AddCard(10), AddCard(7), AddCard(6)).voice
    assert player.coach.voice.wait(5) and heard == ["stand"]


def test_with_nothing_to_decide_it_introduces_itself(play):
    heard = []
    player = play(voice=Voice(lambda recording: heard.append(recording.stem)))
    player.do(AppCommand.VOICE)
    assert player.coach.voice.wait(5) and heard == ["hello"]


@pytest.mark.parametrize("player_there", [False, True])
def test_the_voice_is_only_offered_where_something_can_be_played(play, monkeypatch, player_there):
    def broken(recording):
        raise RuntimeError("no loudspeaker")

    monkeypatch.setattr(coach_module, "system_player", lambda: broken if player_there else None)
    player = play(AppConfig(ui=UiConfig(voice=True)))
    assert player.settled().voice is (True if player_there else None)
    player.do(AddCard(10), AddCard(7), AddCard(6))
    complaint = "The move cannot be said aloud. Is there a loudspeaker?" if player_there else ""
    player.qtbot.waitUntil(lambda: player.settled().status == complaint, timeout=3000)


# -- retraining --------------------------------------------------------------------------------------


class Report:
    def __init__(self, installed, reason):
        self.installed, self.reason = installed, reason


@pytest.mark.parametrize("installed", [True, False])
def test_retraining_takes_the_new_model_only_if_it_was_installed(watching, installed):
    SameThread.instead = {Retrain: Report(installed, "This is what came of it.")}
    watching.do(AppCommand.RETRAIN)
    watching.qtbot.waitUntil(lambda: watching.states[-1].status == "This is what came of it.", timeout=3000)
    assert watching.eyes.words() == (["reload"] if installed else [])
    assert watching.states[-1].level is Level.OK


def test_failed_retraining_is_said_and_can_be_tried_again(watching):
    SameThread.instead = {Retrain: Refusal("It did not work.")}
    for _ in range(2):
        watching.do(AppCommand.RETRAIN)
        watching.qtbot.waitUntil(lambda: watching.states[-1].status == "It did not work.", timeout=3000)
        assert watching.states[-1].level is Level.WARN
        watching.coach._notice = None
        assert watching.settled().status == ""


# -- messages ----------------------------------------------------------------------------------------


def test_too_few_cards_are_explained(play):
    player = play(AppConfig(rules=Rules(decks=1)))
    for value in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        player.do(*[AddCard(value)] * 4)
    player.do(StartNewRound(), *[AddCard(10)] * 12)
    state = player.do(StartNewRound(), AddCard(10), AddCard(10), AddCard(10))
    assert state.cards_left == 1
    assert state.level is Level.WARN and state.status


def test_the_worst_trouble_is_shown(watching):
    watching.coach.notice("Something small.")
    assert watching.settled().status == "Something small."
    watching.eyes.trouble.emit("The screen cannot be captured.")
    state = watching.settled()
    assert (state.level, state.status) == (Level.ERROR, "The screen cannot be captured.")
    watching.do(AppCommand.TOGGLE_PAUSE)
    assert watching.settled().status == "Something small."
    watching.do(AppCommand.TOGGLE_PAUSE)
    watching.eyes.trouble.emit("")
    assert watching.settled().level is Level.OK


def test_a_message_goes_away_by_itself(play, monkeypatch):
    monkeypatch.setattr(coach_module, "_NOTICE", 0.1)
    monkeypatch.setattr(coach_module, "_NOTICE_PER_LETTER", 0.0)
    player = play()
    player.coach.notice("Hello.")
    assert player.settled().status == "Hello."
    player.qtbot.waitUntil(lambda: player.states[-1].status == "", timeout=3000)


def test_a_table_without_cards_for_long_is_mentioned(watching, monkeypatch):
    assert watching.settled().status == ""
    monkeypatch.setattr(coach_module, "_LONG_EMPTY", 0.0)
    watching.qtbot.waitUntil(lambda: "No cards for a while" in watching.states[-1].status, timeout=3000)
    watching.eyes.in_view.emit(2)
    watching.qtbot.waitUntil(lambda: watching.states[-1].status == "", timeout=3000)


def test_our_windows_on_the_table_are_reported_and_painted_over(play):
    panel = (40, 40)
    region = Rect(0, 0, 700, 500)
    player = play(AppConfig(vision=VisionConfig(calibration=replace(TABLE, region=region))), Mode.SCREEN)
    player.coach.panel.move(*panel)
    state = player.settled()
    player.qtbot.waitUntil(lambda: len(player.eyes.places) == 1, timeout=3000)  # no longer at the old place
    (place,) = player.eyes.places
    frame = player.coach.panel.frameGeometry()
    assert (place.x, place.y) == (frame.x(), frame.y())
    assert place.w >= frame.width() and place.h >= frame.height()
    assert state.level is Level.WARN and "covers part of the table" in state.status
    player.coach.panel.move(900, 40)
    assert player.settled().status == ""
    player.do(AppCommand.SHOW_PAD)
    pad = on_screen(player.coach.pad)
    player.qtbot.waitUntil(
        lambda: set(player.eyes.places) == {on_screen(player.coach.panel), pad}, timeout=3000
    )


#: On the right of the small screen of the tests, where the panel goes as long as it has no place.
UNDER_THE_PANEL = replace(TABLE, region=Rect(380, 20, 410, 720))
MOVED_ASIDE = "I have moved aside to see the cards."


def test_the_panel_gives_way_to_the_table_that_was_just_chosen(play):
    player = play(AppConfig(ui=UiConfig(panel_pos=(480, 20))), choose_table=lambda panel: UNDER_THE_PANEL)
    panel = player.coach.panel
    assert panel.pos() == QPoint(480, 20)
    state = player.do(AppCommand.CALIBRATE)
    assert panel.geometry().right() < 380
    assert (state.level, state.status) == (Level.OK, MOVED_ASIDE)
    place = panel.x(), panel.y()
    player.qtbot.waitUntil(lambda: player.coach.config.ui.panel_pos == place, timeout=3000)


def test_it_gives_way_to_the_rest_of_the_table_only_when_that_was_just_chosen(play):
    """Other players may have cards there, but somebody who has put it there before will have had a reason."""
    table = Calibration(Rect(0, 20, 700, 300), (0.5, 0.0, 1.0, 0.4), (0.5, 0.5, 1.0, 1.0))
    ui = UiConfig(compact=True, compact_pos=(10, 30))
    player = play(
        AppConfig(ui=ui, vision=VisionConfig(calibration=table)), Mode.SCREEN, choose_table=lambda _: table
    )
    assert player.coach.panel.pos() == QPoint(10, 30) and player.settled().status == ""
    player.do(AppCommand.CALIBRATE)
    assert player.coach.panel.pos() == QPoint(10, 332)


def test_it_does_not_lie_on_the_cards_when_it_starts_to_watch(play):
    config = AppConfig(ui=UiConfig(panel_pos=(450, 30)), vision=VisionConfig(calibration=UNDER_THE_PANEL))
    player = play(config)
    panel = player.coach.panel
    assert panel.pos() == QPoint(450, 30), "nobody looks at the table"
    assert player.do(AppCommand.MODE_SCREEN).status == MOVED_ASIDE
    assert panel.geometry().right() < 380
    again = play(config, Mode.SCREEN)
    assert again.coach.panel.geometry().right() < 380


def test_it_gives_way_when_the_table_moves_under_it(play):
    left = replace(TABLE, region=Rect(0, 20, 410, 720))
    config = AppConfig(ui=UiConfig(panel_pos=(480, 20)), vision=VisionConfig(calibration=left))
    player = play(config, Mode.SCREEN)
    panel = player.coach.panel
    assert panel.pos() == QPoint(480, 20) and player.settled().status == ""
    player.eyes.moved.emit(UNDER_THE_PANEL.region)
    assert player.settled().status == "The table has moved. I am following it."
    assert panel.geometry().right() < 380


def watching_on_the_left(play):
    """The panel stands beside the table."""
    left = replace(TABLE, region=Rect(0, 20, 410, 720))
    config = AppConfig(ui=UiConfig(panel_pos=(480, 20)), vision=VisionConfig(calibration=left))
    return play(config, Mode.SCREEN), left.region


def test_it_comes_back_when_the_table_has_left_its_place(play):
    """What counts for the next start is where the user wants it, and not where it had to go for a while."""
    player, left = watching_on_the_left(play)
    panel = player.coach.panel
    player.eyes.moved.emit(UNDER_THE_PANEL.region)
    aside = panel.pos()
    assert aside != QPoint(480, 20)
    player.eyes.moved.emit(replace(UNDER_THE_PANEL.region, x=382))
    assert panel.pos() == aside, "it does not trail the table"
    player.qtbot.wait(300)  # it has come to rest
    assert player.coach.config.ui.panel_pos == (480, 20)
    player.eyes.moved.emit(left)
    assert panel.pos() == QPoint(480, 20)
    player.eyes.moved.emit(UNDER_THE_PANEL.region)
    player.coach.close()
    assert load(paths.config_file()).ui.panel_pos == (480, 20)


def test_where_the_user_puts_it_while_it_stands_aside_is_its_place(play):
    player, left = watching_on_the_left(play)
    player.eyes.moved.emit(UNDER_THE_PANEL.region)
    player.coach.panel.move(40, 5)
    player.qtbot.waitUntil(lambda: player.coach.config.ui.panel_pos == (40, 5), timeout=3000)
    player.eyes.moved.emit(replace(left, x=405))
    assert player.coach.panel.pos() == QPoint(40, 5)


def test_put_on_the_cards_it_stays_there_when_the_table_moves_a_little(play):
    """Who does that will have a reason. Only when it would cover much more of them than that, it gives way."""
    player, left = watching_on_the_left(play)
    panel = player.coach.panel
    panel.move(300, 20)
    player.qtbot.waitUntil(lambda: player.coach.config.ui.panel_pos == (300, 20), timeout=3000)
    for shift in (2, 4, -3):
        player.eyes.moved.emit(replace(left, x=left.x + shift))
        assert panel.pos() == QPoint(300, 20)
    player.eyes.moved.emit(replace(left, x=200))
    assert panel.pos() != QPoint(300, 20)
    player.eyes.moved.emit(left)
    assert panel.pos() == QPoint(300, 20)


#: My cards are in the middle, and there is room for others at both sides.
AMONG_OTHERS = Calibration(Rect(0, 0, 700, 500), (0.35, 0.1, 0.6, 0.35), (0.35, 0.55, 0.6, 0.95))


def among_others(**ui) -> AppConfig:
    return AppConfig(ui=UiConfig(**ui), vision=VisionConfig(calibration=AMONG_OTHERS))


def somebody_elses(card_id: int = 3, place: Rect = Rect(100, 300, 14, 20)) -> CardSeen:  # noqa: B008
    return seen(card_id, "5", Zone.OTHER, place=place)


def test_it_is_said_that_the_panel_may_hide_cards_of_other_players(play):
    """They cannot be counted then. On a small screen there is no better place for it."""
    player = play(among_others(panel_pos=(450, 10), compact_pos=(450, 10)), Mode.SCREEN)
    assert player.sees(seen(1, "K"), seen(2, "7", Zone.DEALER)).status == "", "nobody else plays, it seems"
    state = player.sees(somebody_elses())
    assert (state.level, state.status) == (
        Level.WARN,
        "The panel may hide cards of other players. Move it, or make it small with the arrow at its top.",
    )
    assert player.do(AppCommand.COMPACT).status == "", "it ends above them"
    player.coach.panel.move(450, 200)
    assert (
        player.settled().status == "One of my windows may hide cards of other players. Please move it aside."
    )


@pytest.mark.parametrize(
    ("x", "y", "says_so"),
    [
        (690, 240, False),
        (670, 240, False),
        (660, 240, True),
        (440, 240, True),
        (415, 240, True),
        (-50, 240, True),
        (-240, 240, True),
        (-280, 240, False),
        (440, 60, False),
        (440, 80, True),
        (440, 305, True),
        (440, 315, False),
    ],
)
def test_the_rim_of_the_table_and_other_rows_are_no_places_of_others(play, x, y, says_so):
    player = play(among_others(compact=True, compact_pos=(10, 520)), Mode.SCREEN)
    player.sees(somebody_elses())
    assert player.states[-1].status == ""
    player.coach.panel.move(x, y)
    assert ("cards of other players" in player.settled().status) is says_so


def test_all_rows_in_which_others_have_cards_are_known(play):
    """Who sits farther out often has cards that lie higher."""
    player = play(among_others(compact=True, compact_pos=(450, 5)), Mode.SCREEN)
    assert player.sees(somebody_elses()).status == ""
    assert "other players" in player.sees(somebody_elses(4, Rect(20, 180, 14, 20))).status
    assert "other players" in player.sees(somebody_elses(5)).status


def test_a_report_that_may_hide_cards_of_others_is_mentioned_as_long_as_it_is_open(play):
    player = play(among_others(compact=True, compact_pos=(10, 520)), Mode.SCREEN)
    player.do(AppCommand.REPORT)
    player.coach.report.move(450, 20)
    state = player.sees(somebody_elses())
    assert state.status == "One of my windows may hide cards of other players. Please move it aside."
    player.coach.report.close()
    player.qtbot.waitUntil(lambda: player.settled().status == "", timeout=3000)


@pytest.mark.parametrize("what", ["another shoe", "another table"])
def test_who_was_there_may_have_gone(play, what):
    player = play(among_others(panel_pos=(450, 10)), Mode.SCREEN, choose_table=lambda panel: AMONG_OTHERS)
    assert "other players" in player.sees(somebody_elses()).status
    if what == "another shoe":
        player.sees(NewRound(9.0))
        player.do(Shuffle())
    else:
        player.do(AppCommand.CALIBRATE)
        player.coach.panel.move(450, 10)
    assert "other players" not in player.settled().status
    assert "other players" in player.sees(somebody_elses(4)).status


def test_where_the_user_puts_it_it_stays(play):
    player = play(AppConfig(vision=VisionConfig(calibration=UNDER_THE_PANEL)), Mode.SCREEN)
    player.coach.panel.move(450, 30)
    state = player.sees(seen(1, "K"), seen(2, "6", joins=1), seen(3, "7", Zone.DEALER))
    assert (
        state.status
        == "The panel covers part of the table. Move it, or make it small with the arrow at its top."
    )
    player.qtbot.wait(300)
    player.do(StartNewRound())
    assert player.coach.panel.pos() == QPoint(450, 30)


def test_it_unfolds_beside_the_cards(play):
    ui = UiConfig(compact=True, compact_pos=(20, 20), panel_pos=(480, 20))
    player = play(AppConfig(ui=ui, vision=VisionConfig(calibration=UNDER_THE_PANEL)), Mode.SCREEN)
    panel = player.coach.panel
    assert panel.pos() == QPoint(20, 20)
    player.do(AppCommand.COMPACT)
    assert not panel.small and panel.geometry().right() < 380
    player.do(AppCommand.COMPACT)
    assert panel.pos() == QPoint(20, 20)


@pytest.mark.parametrize("command", [AppCommand.SHOW_PAD, AppCommand.REPORT, AppCommand.REVIEW])
def test_a_window_opens_beside_the_cards_and_the_panel(play, command):
    """The pad, the report and the review are about as large as the screen of the tests, so the table is a low one."""
    low = replace(TABLE, region=Rect(0, 0, 800, 100))
    ui = UiConfig(compact=True, compact_pos=(0, 560), pad_pos=(300, 10))
    player = play(AppConfig(ui=ui, vision=VisionConfig(calibration=low)), Mode.SCREEN)
    player.do(command)
    coach = player.coach
    (opened,) = [w for w in (coach.pad, coach.report, coach.review) if w is not None and w.isVisible()]
    assert opened.y() > 100
    assert coach.panel.pos() == QPoint(0, 560)
    if command is AppCommand.SHOW_PAD:
        assert not opened.geometry().intersects(coach.panel.geometry())


@pytest.mark.parametrize("window", [SettingsDialog, QMenu, QMessageBox])
def test_no_window_of_ours_is_taken_for_the_table(watching, window, monkeypatch):
    """The settings say "Reshuffle", and nobody has shuffled. The same goes for menus and messages."""
    monkeypatch.setattr(coach_module, "_FADES", 0.2)
    coach, eyes = watching.coach, watching.eyes
    before = list(eyes.places)
    ours = window(AppConfig(), coach.panel) if window is SettingsDialog else window(coach.panel)
    if window is QMenu:
        ours.addAction("Settings")
    watching.qtbot.addWidget(ours)
    ours.move(1100, 350)
    ours.show()
    first = on_screen(ours)
    assert first in eyes.places and all(place in eyes.places for place in before)
    ours.move(1150, 380)
    second = on_screen(ours)
    assert {first, second} <= set(eyes.places), "a picture may still show it at the old place"
    watching.qtbot.waitUntil(lambda: first not in eyes.places, timeout=3000)
    ours.hide()
    assert second in eyes.places
    watching.qtbot.waitUntil(lambda: eyes.places == before, timeout=3000)


# -- the end -----------------------------------------------------------------------------------------


def test_a_window_moved_just_before_the_end_stays_where_it_was_put(play):
    player = play()
    player.coach.panel.move(33, 44)
    player.coach.close()
    assert load(paths.config_file()).ui.panel_pos == (33, 44)
    player.qtbot.wait(400)  # the window reports its new place only now, and nobody minds


def test_closing_while_the_table_is_being_chosen(play):
    def interrupted(panel):
        player.coach.close()
        return TABLE

    player = play(choose_table=interrupted)
    player.coach.handle(AppCommand.CALIBRATE)
    assert player.eyes.words() == ["pause", "stop"]


def test_quitting(play, monkeypatch):
    quits = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quits.append(True)))
    player = play()
    player.coach.handle(AppCommand.QUIT)
    assert quits and not player.coach.panel.isVisible() and not player.coach.pad.isVisible()
    states = len(player.states)
    player.coach.close()
    player.coach.handle(AddCard(5))
    player.eyes.saw.emit(Sighting((seen(1, "K"),)))
    player.qtbot.wait(50)
    assert len(player.states) == states


def test_a_newly_chosen_table_gets_its_boxes_from_the_cards_on_it(monkeypatch):
    calls = []
    monkeypatch.setattr(coach_module, "calibrate", lambda parent, **how: calls.append((parent, how)))
    coach_module.choose_table("panel")
    assert calls == [("panel", {"look": look_at})]
    assert inspect.signature(Coach).parameters["choose_table"].default is coach_module.choose_table


# -- the money ---------------------------------------------------------------------------------------

#: Mine 10 and 10 against a 9 that draws nothing: 20 against 17 with the 8.
A_WIN = (AddCard(10), AddCard(9), AddCard(10), ReportAction(Action.STAND), AddCard(8))


def told(*amounts):
    """An ``ask_amount`` that gives these answers, one after the other."""
    answers, asked = list(amounts), []

    def ask(parent, question, value):
        asked.append((question, value))
        return answers.pop(0)

    ask.asked = asked
    return ask


def test_the_balance_starts_at_the_bankroll_and_follows_the_rounds(play):
    player = play()
    assert player.states[-1].balance == 10_000 and player.states[-1].last_round is None

    state = player.do(*A_WIN)

    assert state.balance == 10_010  # the shoe was new, so the table minimum
    assert state.last_round == LastRound(10.0, 10.0)


def test_the_next_bet_is_sized_from_the_balance(play):
    player = play(ask_amount=told(3_000.0))
    player.do(AppCommand.CORRECT_BALANCE)
    state = player.do(SetTarget(Zone.OTHER), *[AddCard(value) for value in (5, 6, 4) * 20], StartNewRound())

    expected = engine.suggest_bet(state.edge, replace(player.coach.config.betting, bankroll=3_000.0))
    assert expected.stake > 0  # a shoe without its small cards is worth betting on
    assert state.bet == expected and state.stake == expected.stake


def test_taking_back_the_end_of_a_round_takes_back_the_money(play):
    player = play()
    player.do(*A_WIN)
    state = player.do(Undo())

    assert state.balance == 10_000 and state.last_round is None


def test_the_balance_can_be_corrected_and_is_kept(play):
    ask = told(512.5)
    player = play(ask_amount=ask)
    state = player.do(AppCommand.CORRECT_BALANCE)

    assert state.balance == 512.5
    assert ask.asked[0][1] == 10_000
    player.coach.close()
    assert play().states[-1].balance == 512.5


def test_the_bet_of_the_present_round_can_be_named(play):
    player = play(ask_amount=told(40.0))
    player.do(AddCard(10), AddCard(9), AddCard(10))
    state = player.do(AppCommand.CHANGE_BET)
    assert state.stake == 40

    state = player.do(ReportAction(Action.STAND), AddCard(8))
    assert state.balance == 10_040


def test_the_question_says_which_round_the_bet_is_for(play):
    ask = told(None, None)
    player = play(ask_amount=ask)
    player.do(AppCommand.CHANGE_BET)
    player.do(AddCard(10), AppCommand.CHANGE_BET)

    assert [question for question, _ in ask.asked] == [
        "What will you bet on the next round?",
        "What did you bet on the round on the table?",
    ]


def test_closing_the_question_changes_nothing(play):
    player = play(ask_amount=told(None, None))
    state = player.do(AppCommand.CORRECT_BALANCE, AppCommand.CHANGE_BET)

    assert state.balance == 10_000 and state.stake == 0


def test_another_bankroll_in_the_settings_starts_the_balance_afresh(play):
    player = play()
    player.do(*A_WIN, StartNewRound())
    config = player.coach.config
    player.coach.apply(replace(config, betting=replace(config.betting, bankroll=3_000.0)))

    assert player.settled().balance == 3_000


@pytest.mark.parametrize(
    "content",
    [
        b"{half a",
        b"",
        bytes(90),
        b"[]",
        b"{}",
        b'{"balance": "much", "bankroll": 10000, "last": null}',
        b"[" * 200_000,
    ],
)
def test_it_is_said_that_the_balance_was_lost(play, home, content):
    """The file is damaged, for example because the computer went off. Bets are sized from the balance."""
    paths.bankroll_file().write_bytes(content)
    state = play().states[-1]

    assert state.balance == 10_000
    assert (state.level, state.status) == (Level.WARN, coach_module._BALANCE_LOST)


def test_a_message_waits_until_the_maths_is_ready(play, monkeypatch):
    """The first start after an update takes longer than any message stays."""
    now = [1000.0]
    monkeypatch.setattr(coach_module.time, "monotonic", lambda: now[0])
    player = play()

    def shown_after(seconds: float) -> tuple[Level, str]:
        now[0] += seconds
        player.coach._tick()
        QApplication.processEvents()
        return player.states[-1].level, player.states[-1].status

    player.coach.brain.ready = False
    player.coach.notice("The old file is settings.broken.json.", Level.WARN)
    assert {shown_after(1.0)[0] for _ in range(60)} == {Level.BUSY}
    player.coach.brain.ready = True
    assert shown_after(0.5) == (Level.WARN, "The old file is settings.broken.json.")
    assert shown_after(60.0) == (Level.OK, "")


def test_nothing_is_said_about_the_balance_when_all_is_well(play):
    player = play()
    assert player.states[-1].status == ""
    player.do(*A_WIN, StartNewRound())
    player.coach.close()
    again = play().states[-1]
    assert again.balance == 10_010 and again.status == ""


def saved(**kept) -> bytes:
    """The balance on file."""
    content = {"balance": 437.5, "bankroll": 500.0, "last": None, "right_first": False} | kept
    paths.bankroll_file().write_text(json.dumps(content))
    return paths.bankroll_file().read_bytes()


def test_a_balance_that_cannot_be_read_now_is_not_written_over(play, home, held):
    before = saved()
    held.names = {"bankroll.json"}
    player = play(AppConfig(betting=BettingConfig(bankroll=500.0)))
    state = player.states[-1]
    assert (state.level, state.status, state.balance) == (Level.WARN, coach_module._BALANCE_HELD, 500)
    held.names = set()
    player.do(*A_WIN, StartNewRound())
    player.coach.close()
    assert paths.bankroll_file().read_bytes() == before


def test_a_balance_that_the_user_has_set_right_is_saved_in_any_case(play, home, held):
    saved()
    held.names = {"bankroll.json"}
    player = play(AppConfig(betting=BettingConfig(bankroll=500.0)), ask_amount=told(437.5))
    held.names = set()
    state = player.do(AppCommand.CORRECT_BALANCE)
    assert state.status == "" and state.balance == 437.5
    player.do(*A_WIN, StartNewRound())
    player.files_written()
    assert json.loads(paths.bankroll_file().read_text())["balance"] == 447.5


def test_nothing_is_saved_over_settings_that_could_not_be_read(play, home):
    """All there is to save are the usual ones, and the balance would go with them."""
    save(AppConfig(rules=Rules(decks=2)), paths.config_file())
    before = {file: file.read_bytes() for file in home.glob("*.json")} | {paths.bankroll_file(): saved()}
    player = play(settings_held=True, ask_amount=told(437.5))
    state = player.states[-1]
    assert (state.level, state.status) == (Level.WARN, coach_module._SETTINGS_HELD)
    player.coach.apply(replace(player.coach.config, rules=Rules(decks=6)))
    player.do(*A_WIN, StartNewRound(), AppCommand.COMPACT, AppCommand.CORRECT_BALANCE)
    assert player.states[-1].status == coach_module._SETTINGS_HELD
    player.coach.close()
    assert {file: file.read_bytes() for file in home.glob("*.json")} == before


def test_the_look_of_the_table_stays_with_settings_that_could_not_be_read(play, home):
    paths.table_file().write_bytes(before := a_look().as_png())
    player = play(settings_held=True, choose_table=lambda panel: ELSEWHERE)
    player.do(AppCommand.CALIBRATE)
    player.eyes.look = a_look(120)
    player.coach.close()
    assert paths.table_file().read_bytes() == before


def test_another_bankroll_in_the_settings_is_an_answer_too(play, home):
    """Nothing more is said about a balance that was lost."""
    paths.bankroll_file().write_bytes(b"")
    player = play()
    config = player.coach.config
    player.coach.apply(replace(config, betting=replace(config.betting, bankroll=3_000.0)))
    assert player.settled().status == ""


def test_a_round_left_on_the_table_is_not_counted_again_after_a_restart(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    a_win = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "10"), seen(4, "7", Zone.DEALER))
    player = play(config, Mode.SCREEN)
    assert player.sees(*a_win).balance == 10_010
    player.coach.close()

    again = play(config, Mode.SCREEN)
    assert again.sees(*a_win, first_look=True).balance == 10_010


def test_a_new_round_with_the_same_cards_is_counted_after_a_restart_at_an_empty_table(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    a_win = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "10"), seen(4, "7", Zone.DEALER))
    player = play(config, Mode.SCREEN)
    assert player.sees(*a_win).balance == 10_010
    player.coach.close()

    again = play(config, Mode.SCREEN)
    again.sees(first_look=True)  # nothing lies on the table
    again.sees(a_win[0], first_look=True)  # then cards are dealt, one at a time
    assert again.sees(*a_win[1:]).balance == 10_020


def test_a_round_that_comes_into_view_as_a_whole_after_a_restart_is_not_counted_again(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    a_win = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "10"), seen(4, "7", Zone.DEALER))
    player = play(config, Mode.SCREEN)
    assert player.sees(*a_win).balance == 10_010
    player.coach.close()

    again = play(config, Mode.SCREEN)
    again.sees(first_look=True)  # the simulator's window is not in front yet
    assert again.sees(*a_win, first_look=True).balance == 10_010


def rich_shoe(player):
    """Many small cards have gone to other players and the table is clear: betting on this shoe is worth it."""
    small = ["5"] * 26 + ["4"] * 24 + ["6"] * 20
    player.sees(*[seen(1000 + n, label, Zone.OTHER) for n, label in enumerate(small)])
    return player.sees(NewRound(2000.0))


def test_the_bet_written_down_is_the_one_shown_before_the_deal(watching):
    shown = rich_shoe(watching).stake
    assert shown > 10
    big = ["10"] * 30 + ["A"] * 8  # other players are dealt first, and their cards change the suggestion
    state = watching.sees(*[seen(2000 + n, label, Zone.OTHER) for n, label in enumerate(big)])
    assert state.bet.stake != shown and state.stake == shown

    cards = (seen(3000, "10"), seen(3001, "9"), seen(3002, "10", Zone.DEALER), seen(3003, "8", Zone.DEALER))
    assert watching.sees(*cards).last_round.stake == shown


@pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
def test_the_bet_stays_the_one_before_the_deal_if_a_window_covers_the_cards_of_the_others(watching, way):
    """I have no card yet when that happens. The cards of the others have made the count worse since the deal began."""
    shown = rich_shoe(watching).stake
    others = [seen(2000 + n, label, Zone.OTHER) for n, label in enumerate(["10"] * 30 + ["A"] * 8)]
    assert watching.sees(*others).stake == shown
    for event in a_window_passes(*others, way=way):
        state = watching.sees(event)
    assert state.stake == shown and state.bet.stake != shown
    assert watching.sees(seen(9000, "10")).stake == shown


@pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
def test_also_if_i_say_under_the_window_that_the_shoe_was_shuffled(watching, way):
    """By that the round gets another number."""
    shown = rich_shoe(watching).stake
    others = [seen(2000, "10", Zone.OTHER), seen(2001, "A", Zone.OTHER)]
    watching.sees(*others, ShuffleSeen(2002.0, needs_confirmation=True, reason="x"))
    covers, *goes_away = a_window_passes(*others, way=way)
    watching.sees(covers)
    assert watching.do(AnswerShuffle(True)).stake != shown
    assert watching.sees(*goes_away).stake == shown
    assert watching.sees(seen(9000, "10")).stake == shown


def test_a_table_cleared_and_dealt_at_once_gets_the_bet_that_was_shown_before_it(watching):
    """Some tables take the old cards away only as they deal the new ones."""
    old = rich_shoe(watching).stake
    big = ["10"] * 30 + ["A"] * 8  # these make the next round look much worse
    others = [seen(2000 + n, label, Zone.OTHER) for n, label in enumerate(big)]
    mine = (seen(3000, "10"), seen(3001, "9"), seen(3002, "10", Zone.DEALER), seen(3003, "8", Zone.DEALER))
    state = watching.sees(*others, *mine)
    suggested = state.bet.stake or 10  # sitting out means the smallest bet, if I am dealt in after all
    assert state.stake == old != suggested

    deal = (seen(4001, "5"), seen(4002, "6"), seen(4003, "10", Zone.DEALER))
    assert watching.sees(NewRound(4000.0), *deal).stake == suggested


def test_a_named_bet_stays_with_a_card_taken_back_and_typed_again(play):
    player = play(ask_amount=told(100.0))
    player.do(AppCommand.CHANGE_BET, AddCard(10))
    player.do(Undo())
    state = player.do(AddCard(10), AddCard(10), AddCard(9), SetTarget(Zone.DEALER), AddCard(8))

    assert state.last_round == LastRound(100.0, 100.0)


@pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
def test_the_bet_stays_with_a_round_that_a_window_covered_for_a_while(play, way):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    player = play(config, Mode.SCREEN, ask_amount=told(100.0))
    table = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "9"))
    player.sees(*table)
    player.do(AppCommand.CHANGE_BET)
    state = player.sees(*a_window_passes(*table, way=way))
    assert state.stake == 100 and state.last_round is None

    state = player.sees(seen(300, "7", Zone.DEALER), NewRound(400.0))
    assert state.last_round == LastRound(100.0, 100.0)
    state = player.sees(seen(401, "10"), seen(402, "10", Zone.DEALER), seen(403, "9"))
    assert state.stake != 100


@pytest.mark.parametrize("how", [AppCommand.MODE_SCREEN, AppCommand.CALIBRATE])
def test_a_named_bet_stays_when_the_table_is_looked_at_anew(play, how):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    start = Mode.MANUAL if how is AppCommand.MODE_SCREEN else Mode.SCREEN
    player = play(config, start, ask_amount=told(100.0), choose_table=lambda panel: TABLE)
    if start is Mode.MANUAL:
        player.do(AddCard(10), AddCard(10), AddCard(9))
    else:
        player.sees(seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "9"))
    player.do(AppCommand.CHANGE_BET)
    player.do(how)
    state = player.sees(seen(1, "10"), seen(2, "9"), seen(3, "10", Zone.DEALER), first_look=True)
    if state.question is not None:
        state = player.do(AnswerRound(True))
    state = player.sees(seen(4, "8", Zone.DEALER))

    assert state.last_round == LastRound(100.0, 100.0) and state.balance == 10_100


def test_a_round_that_is_another_one_after_all_has_a_bet_of_its_own(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    player = play(config, Mode.SCREEN, ask_amount=told(50.0), choose_table=lambda panel: TABLE)
    player.do(AppCommand.CHANGE_BET)  # for the round that comes now
    player.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6"), seen(4, "8", Zone.DEALER))
    player.do(AppCommand.CALIBRATE)
    state = player.sees(seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5"), first_look=True)
    assert isinstance(state.question, RoundQuestion)
    state = player.do(AnswerRound(False))
    assert state.stake == 10 and state.last_round == LastRound(-50.0, 50.0) and state.balance == 9_950
    state = player.sees(seen(4, "3"), seen(5, "10", Zone.DEALER), NewRound(6.0))
    assert state.last_round == LastRound(-10.0, 10.0) and state.balance == 9_940
    assert player.sees(seen(7, "7"), seen(8, "6", Zone.DEALER), seen(9, "2")).stake == 10


@pytest.mark.parametrize("again", [(AppCommand.CALIBRATE,), (AppCommand.MODE_MANUAL, AppCommand.MODE_SCREEN)])
def test_a_named_bet_finds_its_round_on_a_table_that_a_window_had_covered_and_that_is_watched_anew(
    play, again
):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    player = play(config, Mode.SCREEN, ask_amount=told(50.0), choose_table=lambda panel: TABLE)
    lost = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6"), seen(4, "8", Zone.DEALER))
    player.sees(*lost)
    player.sees(*a_window_passes(*lost, way=BIT_BY_BIT, second=4), NewRound(70.0))
    player.do(*again)
    player.sees(first_look=True)
    assert player.do(AppCommand.CHANGE_BET).stake == 50
    state = player.sees(seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "K"))
    assert state.stake == 50 and state.last_round == LastRound(-10.0, 10.0)
    state = player.sees(seen(4, "9", Zone.DEALER), NewRound(80.0))
    assert state.last_round == LastRound(-50.0, 50.0) and state.balance == 9_940
    assert player.sees(seen(5, "7"), seen(6, "6", Zone.DEALER), seen(7, "2")).stake == 10


def test_an_answer_given_after_the_next_round_is_dealt_still_goes_to_its_own_round(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    dealt_on = (NewRound(10.0), seen(11, "10"), seen(12, "9", Zone.DEALER))

    def answer_late(parent, question, value):
        player.eyes.saw.emit(Sighting(dealt_on, False))  # the game goes on behind the question
        return 100.0

    player = play(config, Mode.SCREEN, ask_amount=answer_late)
    player.sees(seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "9"), seen(4, "8", Zone.DEALER))
    state = player.do(AppCommand.CHANGE_BET)

    assert state.last_round == LastRound(100.0, 100.0) and state.stake == 10


def test_new_rules_do_not_reprice_rounds_that_are_over(play):
    player = play()
    state = player.do(
        AddCard(10), AddCard(1), AddCard(8), SetTarget(Zone.DEALER), AddCard(6), StartNewRound()
    )
    before = state.balance
    assert before == 10_010
    player.coach.apply(replace(player.coach.config, rules=Rules(hit_soft_17=True)))

    assert player.settled().balance == before


def test_new_rules_count_at_once_for_the_round_on_the_table(play):
    player = play()
    state = player.do(AddCard(10), AddCard(1), AddCard(8), SetTarget(Zone.DEALER), AddCard(6))
    assert state.balance == 10_010  # the dealer stands on a soft 17
    player.coach.apply(replace(player.coach.config, rules=Rules(hit_soft_17=True)))

    assert player.settled().balance == 10_000  # here it has to draw first


def test_a_bust_is_counted_once_across_a_restart_although_the_dealer_turns_over(play):
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    player = play(config, Mode.SCREEN)
    bust = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "6"), seen(4, "10"))
    assert player.sees(*bust).balance == 9_990
    player.coach.close()

    again = play(config, Mode.SCREEN)
    turned = (
        seen(1, "10"),
        seen(2, "6"),
        seen(3, "10"),
        seen(4, "10", Zone.DEALER),
        seen(5, "7", Zone.DEALER),
    )
    assert again.sees(*turned, first_look=True).balance == 9_990


def test_a_balance_below_nothing_is_kept_as_it_is(play, home):
    config = AppConfig(betting=BettingConfig(bankroll=10.0))
    player = play(config)
    bust = (AddCard(10), AddCard(9), AddCard(6), SetTarget(Zone.PLAYER), AddCard(10), StartNewRound())
    state = player.do(*bust, *bust)
    assert state.balance == -10
    player.coach.close()

    assert play(config).states[-1].balance == -10


def test_a_named_bet_is_kept_on_file_at_once(play, home):
    player = play(ask_amount=told(100.0))
    player.do(AddCard(10), AddCard(9), AddCard(8), SetTarget(Zone.DEALER), AddCard(10))
    player.do(AppCommand.CHANGE_BET)
    player.files_written()

    assert json.loads(paths.bankroll_file().read_text())["balance"] == 9_900


# -- adding cards by hand ----------------------------------------------------------------------------


def test_the_panel_asks_whether_a_card_seen_is_the_one_that_was_added(watching):
    watching.do(AddCard(10, Zone.DEALER))
    state = watching.sees(seen(1, "K", Zone.DEALER))

    assert state.question == SameCardQuestion(1, "K", Zone.DEALER)
    assert state.cards_seen == 1 and [c.label for c in state.dealer] == ["K"]
    assert watching.do(AnswerSameCard(1, True)).question is None


def test_the_panel_is_told_what_was_typed_and_what_the_last_rounds_were(play):
    player = play()
    state = player.do(AddCard(10), AddCard(10, Zone.DEALER), AddCard(8), CountCard(5))

    assert [c.label for c in state.added] == ["10", "10", "8", "5"]
    assert state.past == () and not state.round_done

    state = player.do(ReportAction(Action.STAND), AddCard(9, Zone.DEALER))
    assert state.round_done and state.target is Zone.PLAYER

    state = player.do(AddCard(6))
    assert [c.label for c in state.past[0].dealer] == ["10", "9"]
    assert [[c.label for c in hand] for hand in state.past[0].hands] == [["10", "8"]]


def test_only_the_newest_of_the_typed_cards_are_listed(play):
    player = play()
    state = player.do(*[CountCard(value) for value in [2] * 30 + [3]])
    assert len(state.added) == 20 and state.added[-1].label == "3"


def test_a_round_that_starts_by_itself_is_bet_on_as_advised_before_its_first_card(play):
    player = play(ask_amount=told(3_000.0))
    player.do(AppCommand.CORRECT_BALANCE)
    low = [AddCard(value) for value in (5, 6, 4) * 20]
    offered = player.do(SetTarget(Zone.OTHER), *low, StartNewRound()).stake
    player.do(AddCard(10), AddCard(10, Zone.DEALER), AddCard(8), ReportAction(Action.STAND))
    before = player.do(AddCard(9, Zone.DEALER), *[CountCard(10)] * 80)
    assert before.round_done and before.bet.sit_out and offered > 10

    state = player.do(AddCard(5))
    assert state.stake == 10  # sitting out means the smallest bet, if I am dealt in after all


def test_a_correction_of_the_last_round_moves_the_money(play):
    player = play()
    state = player.do(*A_WIN, StartNewRound())
    assert state.balance == 10_010

    mine = state.past[0].hands[0][0]
    state = player.do(CorrectCard(mine.card_id, "5"))
    assert state.balance == 9_990


# -- test me ------------------------------------------------------------------------------------------


TESTING = AppConfig(ui=UiConfig(test_me=True))


def sixteen(player) -> PanelState:
    """16 against a 10: hitting is a shade better than standing, and doubling is much worse."""
    return player.do(AddCard(10), AddCard(10), AddCard(6))


def test_the_best_move_is_held_back_until_i_have_said_mine(play):
    player = play(TESTING)
    state = sixteen(player)
    (hand,) = state.hands
    assert state.test_me and hand.hidden and hand.guess is None and hand.advice is not None
    best = hand.advice.best
    state = player.do(AnswerMove(best))
    (hand,) = state.hands
    assert not hand.hidden and hand.guess == Guess(best, best, 0.0) and hand.guess.right
    assert state.score == (1, 1)


def test_a_wrong_answer_says_what_it_would_have_cost(play):
    player = play(TESTING)
    evs = sixteen(player).hands[0].advice.evs
    state = player.do(AnswerMove(Action.DOUBLE))
    guess = state.hands[0].guess
    assert guess.chosen is Action.DOUBLE and guess.best is Action.HIT and not guess.right
    assert guess.cost == pytest.approx(max(evs.values()) - evs[Action.DOUBLE])
    assert state.score == (0, 1)


def test_only_the_first_answer_counts(play):
    player = play(TESTING)
    best = sixteen(player).hands[0].advice.best
    state = player.do(AnswerMove(Action.DOUBLE), AnswerMove(best))
    assert state.hands[0].guess.chosen is Action.DOUBLE and state.score == (0, 1)


def test_a_move_that_the_hand_does_not_have_is_no_answer(play):
    player = play(TESTING)
    sixteen(player)
    state = player.do(AnswerMove(Action.SPLIT), AnswerMove(Action.INSURANCE))
    assert state.hands[0].hidden and state.score == (0, 0)


def test_where_there_is_nothing_to_decide_nothing_is_asked(play):
    player = play(TESTING)
    state = player.do(
        AddCard(10), AddCard(1), AddCard(1), AnswerMove(Action.STAND)
    )  # a blackjack against an ace
    assert state.hands[0].status == "blackjack" and not state.hands[0].hidden and state.score == (0, 0)


def test_an_answer_that_comes_before_the_maths_is_ready_is_kept(play):
    player = play(TESTING)
    player.do(AddCard(10), AddCard(10))
    state = player.do(AddCard(6), AnswerMove(Action.HIT))  # in the same breath
    assert not state.hands[0].hidden and state.hands[0].guess.right and state.score == (1, 1)


@pytest.fixture
def tested(play):
    """Test me, at a table on the screen that plays as the trainer does."""
    rules = Rules(decks=6, hit_soft_17=True, surrender=SurrenderRule.LATE, double_after_split=True)
    return play(replace(TESTING, rules=rules, vision=VisionConfig(calibration=TABLE)), Mode.SCREEN)


def deal(player, mine, up) -> PanelState:
    first, second = mine
    return player.sees(seen(1, first), seen(2, up, Zone.DEALER), seen(3, second))


@pytest.mark.parametrize("say", [AnswerMove, ReportAction])
def test_the_best_move_is_taken_as_done_once_i_have_said_it(play, say):
    player = play(TESTING)
    player.do(AddCard(10), AddCard(6), AddCard(6))
    state = player.do(say(Action.STAND))
    (hand,) = state.hands
    assert hand.status == "done" and hand.guess.right and state.score == (1, 1)
    assert state.target is Zone.DEALER
    state = player.do(AddCard(10))
    assert [c.label for c in state.dealer] == ["6", "10"]


@pytest.mark.parametrize("say", [AnswerMove, ReportAction])
def test_a_wrong_answer_is_no_move(play, say):
    """The panel has just named a better one, and that is what I do now."""
    player = play(TESTING)
    sixteen(player)
    state = player.do(say(Action.STAND))
    (hand,) = state.hands
    assert hand.status == "playing" and not hand.hidden and not hand.guess.right and state.score == (0, 1)
    state = player.do(AddCard(2))
    assert [c.label for c in state.hands[0].cards] == ["10", "6", "2"]


def test_what_i_say_after_my_answer_is_what_i_did(play):
    player = play(TESTING)
    sixteen(player)
    state = player.do(ReportAction(Action.STAND))
    state = player.do(ReportAction(Action.STAND))
    assert state.hands[0].status == "done" and state.target is Zone.DEALER
    assert state.score == (0, 1)


@pytest.mark.parametrize("say", [AnswerMove, ReportAction])
@pytest.mark.parametrize("said", [Action.DOUBLE, Action.HIT])  # wrong, and right
def test_undo_takes_back_the_answer_and_no_card(play, say, said):
    player = play(TESTING)
    sixteen(player)
    assert player.do(say(said)).score[1] == 1
    state = player.do(Undo())
    (hand,) = state.hands
    assert [c.label for c in hand.cards] == ["10", "6"] and hand.status == "playing"
    assert state.score == (0, 0) and hand.guess is None
    assert not hand.hidden, "the best move has been on the panel"
    state = player.do(Undo())
    assert [c.label for c in state.hands[0].cards] == ["10"]


def test_undo_takes_back_one_thing_after_the_other(play):
    player = play(TESTING)
    sixteen(player)
    player.do(AnswerMove(Action.DOUBLE))
    player.do(AddCard(5, Zone.OTHER))
    state = player.do(Undo())
    assert not state.others and state.score == (0, 1)
    assert player.do(Undo()).score == (0, 0)


def test_an_answer_taken_back_before_the_maths_was_ready_may_be_given_again(play):
    player = play(TESTING)
    state = player.do(AddCard(10), AddCard(10), AddCard(6), AnswerMove(Action.DOUBLE), Undo())
    (hand,) = state.hands
    assert [c.label for c in hand.cards] == ["10", "6"] and hand.hidden and state.score == (0, 0)
    assert player.do(AnswerMove(Action.HIT)).score == (1, 1)


def test_undo_does_not_stop_at_an_answer_that_is_not_shown(play):
    """Test me has been switched off: nothing on the panel would change."""
    player = play(TESTING)
    sixteen(player)
    player.do(AnswerMove(Action.DOUBLE))
    player.do(AppCommand.TEST_ME)
    assert [c.label for c in player.do(Undo()).hands[0].cards] == ["10"]


def test_an_answer_that_was_taken_back_is_not_in_the_log(play, home):
    player = play(TESTING)
    sixteen(player)
    player.do(AnswerMove(Action.DOUBLE))
    player.do(Undo())
    player.do(ReportAction(Action.STAND))
    player.do(AddCard(10), StartNewRound())
    player.coach.close()
    assert [row["chosen"] for row in decisions(home)] == ["stand"]


def test_what_i_did_before_the_maths_was_ready_is_done(play):
    """Nobody had named a better move by then."""
    player = play(TESTING)
    state = player.do(AddCard(10), AddCard(10), AddCard(6), ReportAction(Action.STAND), AddCard(7))
    assert [c.label for c in state.dealer] == ["10", "7"]
    assert state.hands[0].guess.chosen is Action.STAND and state.score == (0, 1)


def test_the_round_that_my_word_ends_is_paid_before_the_next_bet(play):
    """All in one breath: the next round begins before the maths is ready."""
    player = play(replace(TESTING, rules=Rules(surrender=SurrenderRule.LATE)))
    state = player.do(AddCard(10), AddCard(10), AddCard(6), ReportAction(Action.SURRENDER), StartNewRound())
    assert state.last_round.net == -0.5 * state.last_round.stake


def test_where_the_maths_has_no_answer_my_word_is_enough(play, monkeypatch):
    player = play(TESTING)
    monkeypatch.setitem(SameThread.instead, brain_module.AboutHand, Refusal("Too few cards."))
    state = player.do(AddCard(10), AddCard(10), AddCard(6), ReportAction(Action.STAND))
    assert state.hands[0].status == "done" and state.target is Zone.DEALER and state.score == (0, 0)


@pytest.mark.parametrize("say", [AnswerMove, ReportAction])
@pytest.mark.parametrize(
    ("mine", "up", "said", "drawn", "hole", "net"),
    [
        (("10", "3"), "6", Action.HIT, (), ("10", "9"), 1),
        (("10", "4"), "10", Action.SURRENDER, ("7",), ("10",), 1),
        (("5", "4"), "10", Action.DOUBLE, ("2", "10"), ("10",), 1),
        (("10", "2"), "10", Action.STAND, ("2", "7"), ("10",), 1),
        (("6", "5"), "6", Action.HIT, ("9",), ("10", "9"), 2),
    ],
)
def test_after_a_wrong_answer_the_round_is_what_the_cards_show(tested, say, mine, up, said, drawn, hole, net):
    """I answer wrong, and then play the move that the panel names."""
    deal(tested, mine, up)
    state = tested.do(say(said))
    assert not state.hands[0].guess.right
    for n, label in enumerate(drawn, start=4):
        state = tested.sees(seen(n, label))
        assert state.hands[0].status != "done" or net == 2
    for n, label in enumerate(hole, start=10):
        tested.sees(seen(n, label, Zone.DEALER))
    state = tested.sees(NewRound(30.0))
    assert state.last_round.net == net * state.last_round.stake
    (played,) = tested.coach.money.played
    assert played.mistakes == 0 and played.ev_lost == 0


def test_a_double_that_i_have_said_is_over_with_its_card(tested):
    """The card may lie upright. Without my word there would be a question about a hand that cannot be played."""
    deal(tested, ("6", "5"), "6")
    tested.do(AnswerMove(Action.DOUBLE))
    (hand,) = tested.sees(seen(4, "4")).hands
    assert hand.status == "done" and not hand.hidden


def test_after_a_right_answer_i_may_say_that_i_did_something_else(tested, home):
    """11 against a 6 is to be doubled, and I have said so. But then I only hit."""
    deal(tested, ("6", "5"), "6")
    assert tested.do(AnswerMove(Action.DOUBLE)).hands[0].guess.right
    tested.do(ReportAction(Action.HIT))
    assert tested.sees(seen(4, "9")).hands[0].status == "playing"
    state = tested.sees(seen(5, "10", Zone.DEALER), seen(6, "9", Zone.DEALER), NewRound(20.0))
    assert state.last_round.net == state.last_round.stake and state.score == (1, 1)
    (played,) = tested.coach.money.played
    assert (played.moves, played.mistakes) == (2, 1)
    tested.coach.close()
    assert [row["chosen"] for row in decisions(home)] == ["double", "stand"], "the log has what I said"


@pytest.mark.parametrize(
    ("mine", "said"),
    [(("6", "5"), Action.DOUBLE), (("10", "4"), Action.HIT), (("10", "6"), Action.SURRENDER)],
)
def test_a_right_answer_is_no_mistake_if_the_dealer_then_shows_a_blackjack(tested, home, mine, said):
    """He had looked before I could do it. So it cost one bet, whatever I said."""
    deal(tested, mine, "10")
    assert tested.do(AnswerMove(said)).hands[0].guess.right
    state = tested.sees(seen(4, "A", Zone.DEALER), NewRound(9.0))
    assert state.last_round.net == -state.last_round.stake
    (played,) = tested.coach.money.played
    assert (played.moves, played.mistakes) == (1, 0)
    tested.coach.close()
    assert [row["chosen"] for row in decisions(home)] == [said.value]


@pytest.mark.parametrize("surrender", [SurrenderRule.LATE, SurrenderRule.NONE])
def test_and_a_wrong_one_is_in_the_log_like_any_other(tested, home, surrender):
    """The panel has counted it, so the review has to show it. But I have not played that hand."""
    tested.coach.config = replace(tested.coach.config, rules=Rules(decks=6, surrender=surrender))
    tested.coach.session.set_rules(tested.coach.config.rules)
    deal(tested, ("10", "6"), "10")
    assert tested.do(AnswerMove(Action.STAND)).score == (0, 1)
    state = tested.sees(seen(4, "A", Zone.DEALER), NewRound(9.0))
    assert state.last_round.net == -state.last_round.stake
    (played,) = tested.coach.money.played
    assert (played.moves, played.mistakes, played.unjudged) == (0, 0, 0)
    tested.coach.close()
    assert [(row["chosen"], row["chosen_from"]) for row in decisions(home)] == [("stand", "reported")]


def test_a_hand_that_the_dealers_blackjack_cut_short_is_no_decision_without_an_answer(tested):
    deal(tested, ("10", "6"), "10")
    state = tested.sees(seen(4, "A", Zone.DEALER), NewRound(9.0))
    (played,) = tested.coach.money.played
    assert (played.moves, played.unjudged) == (0, 0) and state.decisions_logged == 0


def soon(player, *events) -> None:
    """These are seen in the same breath as what comes next: the maths is not ready in between."""
    player.eyes.saw.emit(Sighting(tuple(events), False))


def test_a_neighbours_card_says_nothing_about_my_move(tested):
    """I am wrong, and nobody has named the better move yet when that card comes."""
    tested.sees(seen(1, "5"), seen(2, "10", Zone.DEALER))
    soon(tested, seen(3, "4"))
    tested.coach.handle(AnswerMove(Action.DOUBLE))
    soon(tested, seen(20, "7", Zone.OTHER))
    (hand,) = tested.settled().hands
    assert hand.status == "playing" and hand.guess.best is Action.HIT
    (hand,) = tested.sees(seen(4, "9")).hands
    assert hand.status == "playing" and hand.hidden  # a hit, as the panel has advised, and a new question


def test_if_i_was_right_my_move_is_done_all_the_same(tested):
    tested.sees(seen(1, "10"), seen(2, "6", Zone.DEALER))
    soon(tested, seen(3, "3"))
    tested.coach.handle(AnswerMove(Action.STAND))
    soon(tested, seen(20, "7", Zone.OTHER))
    (hand,) = tested.settled().hands
    assert hand.status == "done" and hand.guess.right


def test_my_own_card_shows_that_i_have_played(tested):
    """As before: nobody has named a better move by then, so it is the card of the double."""
    tested.sees(seen(1, "5"), seen(2, "10", Zone.DEALER))
    soon(tested, seen(3, "4"))
    tested.coach.handle(AnswerMove(Action.DOUBLE))
    soon(tested, seen(4, "9"))
    assert tested.settled().hands[0].status == "done"


A_LONG_TIME = 60_000  # for a double click, in milliseconds


@pytest.mark.parametrize(("within", "then"), [(A_LONG_TIME, "playing"), (0, "done")])
def test_a_double_click_is_one_answer(tested, within, then):
    """Its second half does not say that I have done what I had just said. A click that comes later does."""
    deal(tested, ("5", "4"), "10")
    QApplication.setDoubleClickInterval(within)
    tested.do(ReportAction(Action.DOUBLE), ReportAction(Action.DOUBLE))
    (hand,) = tested.sees(seen(4, "9")).hands
    assert hand.status == then


@pytest.mark.parametrize("again", [Action.STAND, Action.HIT])
def test_nor_does_it_answer_the_next_question(tested, again):
    """Which may have another key in that place."""
    eights_split_against_6(tested)
    tested.do(PickHand(0))  # so the last answer was another click
    QApplication.setDoubleClickInterval(A_LONG_TIME)
    state = tested.do(AnswerMove(Action.STAND), AnswerMove(again))
    assert state.score == (2, 2) and [hand.hidden for hand in state.hands] == [False, True]
    QApplication.setDoubleClickInterval(0)
    assert tested.do(AnswerMove(Action.DOUBLE)).score == (3, 3)


def test_a_card_that_i_type_after_my_answer_is_no_double_click(play):
    player = play(TESTING)
    sixteen(player)
    QApplication.setDoubleClickInterval(A_LONG_TIME)
    state = player.do(AnswerMove(Action.HIT), AddCard(2), AnswerMove(Action.STAND))
    assert state.score == (2, 2)


def cover(player, *cards) -> None:
    """Something covers the table for a moment, and the round seems to be over."""
    player.sees(NewRound(9.0))
    player.sees(RoundGoesOn(cards))


def test_an_answer_is_in_the_log_also_when_the_round_had_seemed_to_be_over(tested, home):
    deal(tested, ("10", "9"), "10")
    cover(tested, 1, 2, 3)
    assert tested.do(AnswerMove(Action.DOUBLE)).score == (0, 1)
    tested.sees(seen(4, "K", Zone.DEALER), NewRound(15.0))
    tested.coach.close()
    assert [row["chosen"] for row in decisions(home)] == ["double"]


def test_and_one_that_was_taken_back_is_not(tested, home):
    deal(tested, ("10", "9"), "10")
    tested.do(AnswerMove(Action.DOUBLE))
    cover(tested, 1, 2, 3)
    assert tested.do(Undo()).score == (0, 0)
    tested.sees(seen(4, "K", Zone.DEALER), NewRound(15.0))
    tested.coach.close()
    assert [row["chosen"] for row in decisions(home)] == ["stand"]


@pytest.fixture(params=["by me", "by the screen"])
def put_right(request):
    """A card turns out to be another one than it was read as: I say so, or the screen does."""

    def now(player, card_id, label) -> PanelState:
        if request.param == "by me":
            return player.do(CorrectCard(card_id, label))
        return player.sees(CardRelabelled(card_id, label))

    return now


def test_an_answer_goes_for_the_cards_that_it_was_given_for(tested, put_right):
    """9 against a 6 is a double. The 6 is a 10, and against that it is a hit: one card, and the single bet won."""
    deal(tested, ("5", "4"), "6")
    assert tested.do(AnswerMove(Action.DOUBLE)).hands[0].guess.right
    (hand,) = put_right(tested, 2, "10").hands
    assert hand.hidden and hand.status == "playing"
    assert tested.do(AnswerMove(Action.HIT)).hands[0].guess.right
    (hand,) = tested.sees(seen(4, "9")).hands
    assert hand.status == "playing"
    state = tested.sees(seen(5, "7", Zone.DEALER), NewRound(20.0))
    assert state.last_round.net == state.last_round.stake and state.score[1] == 2
    assert [(m.counted, m.assumed) for m in state.past[0].moves] == [(Action.HIT, False)]
    (played,) = tested.coach.money.played
    assert played.mistakes == 0


def test_a_hand_given_up_that_was_another_one_is_still_to_be_played(tested, put_right):
    """16 against a 10 is given up. My 6 is a 3, and nobody gives up 13: I stand on it, and the dealer busts."""
    deal(tested, ("10", "6"), "10")
    assert tested.do(AnswerMove(Action.SURRENDER)).hands[0].status == "done"
    (hand,) = put_right(tested, 3, "3").hands
    assert hand.status == "playing" and hand.hidden
    tested.sees(seen(4, "6", Zone.DEALER), seen(5, "K", Zone.DEALER))
    state = tested.sees(NewRound(20.0))
    assert state.last_round.net == state.last_round.stake


def test_an_answer_about_a_card_that_the_app_was_unsure_of(tested):
    tested.sees(seen(1, "5"), seen(2, "6", Zone.DEALER, needs_confirmation=True), seen(3, "4"))
    state = tested.do(AnswerMove(Action.DOUBLE))
    assert state.question is not None and state.hands[0].guess.right
    (hand,) = tested.do(CorrectCard(2, "10")).hands
    assert hand.hidden
    assert tested.sees(seen(4, "9")).hands[0].status == "playing"


def test_the_next_typed_card_is_mine_if_my_answer_was_about_other_cards(play):
    """16 against a 10, given up. But the 6 is a 3: 13 is hit, and the 8 makes 21."""
    player = play(replace(TESTING, rules=Rules(surrender=SurrenderRule.LATE)))
    state = sixteen(player)
    player.do(AnswerMove(Action.SURRENDER))
    state = player.do(CorrectCard(state.hands[0].cards[1].card_id, "3"))
    assert state.hands[0].hidden and state.target is Zone.PLAYER
    state = player.do(AnswerMove(Action.HIT), AddCard(8))
    assert [c.label for c in state.hands[0].cards] == ["10", "3", "8"] and state.hands[0].status == "21"


def test_a_pair_that_was_none_is_not_split(play):
    player = play(TESTING)
    player.do(AddCard(8), AddCard(6), AddCard(8))
    state = player.do(AnswerMove(Action.SPLIT))
    assert len(state.hands) == 2
    (hand,) = player.do(CorrectCard(state.hands[1].cards[0].card_id, "3")).hands
    assert [c.label for c in hand.cards] == ["8", "3"] and hand.hidden


def test_if_the_card_was_read_right_at_first_my_answer_counts_again(play):
    """Undo takes the correction back, or I correct it once more."""
    for again in (Undo(), None):
        player = play(TESTING)
        player.do(AddCard(10), AddCard(6), AddCard(6))
        state = player.do(AnswerMove(Action.STAND))
        up = state.dealer[0].card_id
        assert player.do(CorrectCard(up, "10")).hands[0].status == "playing"
        state = player.do(again or CorrectCard(up, "6"))
        (hand,) = state.hands
        assert hand.status == "done" and hand.guess.right and not hand.hidden
        assert state.target is Zone.DEALER and state.score == (1, 1)


def test_undo_after_that_takes_back_the_answer(play):
    player = play(TESTING)
    player.do(AddCard(10), AddCard(6), AddCard(6))
    state = player.do(AnswerMove(Action.STAND))
    player.do(CorrectCard(state.dealer[0].card_id, "10"))
    player.do(AnswerMove(Action.HIT))
    assert player.do(Undo()).score == (1, 1)
    assert player.do(Undo()).dealer[0].label == "6"
    state = player.do(Undo())
    assert state.score == (0, 0) and state.hands[0].status == "playing" and len(state.hands[0].cards) == 2


def test_a_picture_card_read_as_another_one_changes_nothing(tested, put_right):
    deal(tested, ("J", "6"), "6")
    tested.do(AnswerMove(Action.STAND))
    (hand,) = put_right(tested, 1, "K").hands
    assert hand.status == "done" and not hand.hidden


def test_what_was_done_before_a_card_was_put_right_stays_done(tested, put_right):
    """I have doubled by then, whatever the dealer's card was."""
    deal(tested, ("6", "5"), "6")
    tested.do(AnswerMove(Action.DOUBLE))
    tested.sees(seen(4, "9"))
    state = put_right(tested, 2, "5")
    (hand,) = state.hands
    assert hand.status == "done" and not hand.hidden
    state = tested.sees(seen(5, "10", Zone.DEALER), seen(6, "9", Zone.DEALER), NewRound(20.0))
    assert state.last_round.net == 2 * state.last_round.stake


def test_also_if_its_card_was_typed_before_it_was_seen(tested, put_right):
    deal(tested, ("6", "5"), "5")
    tested.do(AnswerMove(Action.DOUBLE), AddCard(4, Zone.PLAYER))
    question = tested.sees(seen(4, "4")).question
    assert isinstance(question, SameCardQuestion)
    tested.do(AnswerSameCard(question.card_id, True))
    (hand,) = put_right(tested, 2, "6").hands
    assert hand.status == "done" and not hand.hidden
    state = tested.sees(seen(5, "10", Zone.DEALER), seen(6, "10", Zone.DEALER), NewRound(20.0))
    assert state.last_round.net == 2 * state.last_round.stake


def test_a_neighbours_card_is_no_sign_that_i_have_done_what_i_said(tested, put_right):
    deal(tested, ("5", "4"), "6")
    tested.do(AnswerMove(Action.DOUBLE))
    tested.sees(seen(4, "9", Zone.OTHER))
    assert put_right(tested, 2, "10").hands[0].hidden
    tested.do(AnswerMove(Action.HIT))
    state = tested.sees(seen(5, "9"), seen(6, "7", Zone.DEALER), NewRound(20.0))
    assert state.last_round.net == state.last_round.stake


def test_an_answer_about_one_split_hand_stays_when_the_next_one_is_asked_about(tested):
    """18 stands, and 11 doubles. Then the dealer's 6 is a 10: 11 is asked about again, 18 is over and done."""
    eights_split_against_6(tested)
    tested.do(AnswerMove(Action.STAND))
    tested.do(AnswerMove(Action.DOUBLE))
    state = tested.do(CorrectCard(2, "10"))
    assert [h.status for h in state.hands] == ["done", "playing"] and state.active_hand == 1
    assert state.hands[1].hidden
    tested.do(AnswerMove(Action.HIT))
    assert tested.sees(seen(6, "2", joins=5)).hands[1].status == "playing"


def test_what_i_did_is_done_whatever_the_cards_turn_out_to_be(tested):
    """That is no answer: I have said it after I had seen the best move."""
    deal(tested, ("10", "6"), "10")
    tested.do(AnswerMove(Action.HIT))
    tested.do(ReportAction(Action.STAND))
    assert tested.do(CorrectCard(3, "5")).hands[0].status == "done"


@pytest.mark.parametrize(
    ("mine", "up", "drawn", "hole", "logged"),
    [
        (("10", "6"), "10", (), ("4", "9"), ["stand"]),  # giving up is best
        (("6", "5"), "6", ("9",), ("10", "9"), ["hit", "stand"]),  # doubling is best
    ],
)
def test_without_an_answer_the_round_is_what_the_cards_show(tested, home, mine, up, drawn, hole, logged):
    """The panel has not shown the best move, so nothing says that it was played."""
    assert deal(tested, mine, up).hands[0].hidden
    for n, label in enumerate(drawn, start=4):
        tested.sees(seen(n, label))
    for n, label in enumerate(hole, start=10):
        tested.sees(seen(n, label, Zone.DEALER))
    state = tested.sees(NewRound(30.0))
    assert state.last_round.net == state.last_round.stake and state.last_round.assumed is None
    (played,) = tested.coach.money.played
    assert (played.moves, played.mistakes) == (len(logged), 1)
    tested.coach.close()
    assert [(row["chosen"], row["chosen_from"]) for row in decisions(home)] == [
        (move, "inferred") for move in logged
    ]


def test_i_gave_up_though_hitting_was_better(tested):
    """The cards show that the better move was not played. So I did what I had said."""
    deal(tested, ("10", "4"), "10")
    tested.do(AnswerMove(Action.SURRENDER))
    tested.sees(seen(4, "10", Zone.DEALER))
    state = tested.sees(NewRound(30.0))
    assert state.last_round.net == -0.5 * state.last_round.stake


def test_a_new_card_is_a_new_question_and_the_same_cards_are_not(play):
    player = play(TESTING)
    sixteen(player)
    player.do(AnswerMove(Action.HIT))
    state = player.do(AddCard(2))
    assert state.hands[0].hidden and state.hands[0].guess is None and state.score == (1, 1)
    state = player.do(Undo())
    assert not state.hands[0].hidden and state.hands[0].guess.chosen is Action.HIT
    state = player.do(AddCard(3, Zone.OTHER))  # somebody else's changes the shoe, not the question
    assert not state.hands[0].hidden and state.score == (1, 1)


def test_a_shuffle_that_was_missed_asks_nothing_twice(tested, home):
    """ "Yes, shuffled" gives the round on the table another number, and the shoe as well."""
    tested.sees(seen(1, "9"), seen(2, "7", Zone.DEALER), seen(3, "10"), seen(4, "10", Zone.DEALER))
    tested.sees(NewRound(5.0), ShuffleSeen(6.0, needs_confirmation=True, reason="The cards were gathered."))
    tested.sees(seen(7, "10"), seen(8, "10", Zone.DEALER), seen(9, "6"))
    before = tested.do(AnswerMove(Action.DOUBLE))
    state = tested.do(AnswerShuffle(True))
    assert (before.shoe, state.shoe) == (1, 2)
    (hand,) = state.hands
    assert not hand.hidden and hand.guess.chosen is Action.DOUBLE and state.score == (0, 1)
    assert not tested.do(Undo()).hands[0].hidden
    tested.do(AnswerShuffle(True))
    tested.sees(seen(11, "9", Zone.DEALER), NewRound(20.0))
    tested.coach.close()
    assert [(row["shoe"], row["cards"], row["chosen"]) for row in decisions(home)][-1] == (
        2,
        "10,6",
        "double",
    )


def test_a_second_pair_is_a_new_question(play):
    """Also one that cannot be split any more, although it has the same cards as the pair before."""
    player = play(replace(TESTING, rules=Rules(max_split_hands=3)))
    player.do(AddCard(8), AddCard(10), AddCard(8))
    for score in (1, 2):
        state = player.do(AnswerMove(Action.SPLIT))
        assert state.score == (score, score)
        state = player.do(AddCard(8))
        assert state.hands[0].hidden
    assert Action.SPLIT not in state.hands[0].advice.evs
    player.do(AnswerMove(Action.HIT))
    player.do(NextHand(), AddCard(10), NextHand())


def eights_split_against_6(player) -> PanelState:
    """A ten and a three are dealt to the two hands at once: 18 on the left, 11 on the right."""
    deal(player, ("8", "8"), "6")
    player.do(AnswerMove(Action.SPLIT))
    player.sees(HandsLayout(((1,), (3,))))
    return player.sees(seen(4, "10", joins=1), replace(seen(5, "3", joins=3), t=4.2))


def test_split_hands_that_are_dealt_at_once_are_asked_one_after_the_other(tested):
    state = eights_split_against_6(tested)
    assert state.active_hand == 0 and [h.hidden for h in state.hands] == [True, True]
    state = tested.do(AnswerMove(Action.STAND))
    assert state.active_hand == 1 and [h.hidden for h in state.hands] == [False, True]
    state = tested.do(AnswerMove(Action.DOUBLE))
    assert state.score == (3, 3) and not any(h.hidden for h in state.hands)


def test_after_a_wrong_answer_a_click_leads_to_the_question_of_the_other_hand(tested):
    eights_split_against_6(tested)
    state = tested.do(AnswerMove(Action.HIT))  # on 18
    assert state.active_hand == 0 and state.hands[0].guess.best is Action.STAND
    key(tested.coach.panel, "Right: your move?").click()
    state = tested.settled()
    assert state.active_hand == 1 and state.hands[1].hidden
    state = tested.do(AnswerMove(Action.DOUBLE))
    assert state.score == (2, 3) and not state.hands[1].hidden


def test_a_click_on_a_hand_that_is_over_leaves_the_game_where_it_is(tested):
    """What I say next is about the hand that is being played."""
    eights_split_against_6(tested)
    tested.do(AnswerMove(Action.STAND))
    tested.coach.panel.table.mine[0].tag.click()
    assert tested.settled().active_hand == 1
    tested.do(PickHand(0))  # the click may have been on its way when the hand ended
    assert tested.do(AnswerMove(Action.DOUBLE)).hands[1].guess.right


def test_undo_takes_back_the_answers_about_both_hands_the_last_one_first(tested):
    eights_split_against_6(tested)
    tested.do(AnswerMove(Action.HIT))  # on 18
    tested.do(PickHand(1))
    assert tested.do(AnswerMove(Action.STAND)).score == (1, 3)  # on 11
    state = tested.do(Undo())
    assert state.score == (1, 2) and [h.guess is None for h in state.hands] == [False, True]
    assert state.active_hand == 1 and tested.do(Undo()).active_hand == 0  # the click on it
    state = tested.do(Undo())
    assert state.score == (1, 1) and [h.guess is None for h in state.hands] == [True, True]
    assert [len(h.cards) for h in state.hands] == [2, 2]


def test_whether_a_split_was_right_is_shown_until_one_of_the_two_hands_has_its_card(play):
    player = play(TESTING)
    player.do(AddCard(8), AddCard(6), AddCard(8))
    state = player.do(AnswerMove(Action.SPLIT))
    assert [h.status for h in state.hands] == ["waiting", "waiting"]
    assert [h.guess.chosen for h in state.hands] == [Action.SPLIT] * 2 and state.hands[0].guess.right
    state = player.do(AddCard(3))
    assert state.hands[0].hidden and [h.guess for h in state.hands] == [None, None]


def test_also_when_it_was_wrong(tested):
    deal(tested, ("10", "10"), "6")
    assert not tested.do(AnswerMove(Action.SPLIT)).hands[0].guess.right
    state = tested.sees(HandsLayout(((1,), (3,))))
    assert [(h.status, h.guess.best) for h in state.hands] == [("waiting", Action.STAND)] * 2


def test_the_second_split_has_a_verdict_of_its_own(play):
    player = play(replace(TESTING, rules=Rules(max_split_hands=4)))
    player.do(AddCard(8), AddCard(6), AddCard(8))
    player.do(AnswerMove(Action.SPLIT))
    player.do(AddCard(10))
    player.do(AnswerMove(Action.HIT))  # on 18
    first = player.do(NextHand(), AddCard(8))
    assert first.hands[1].hidden and first.hands[1].guess is None
    state = player.do(AnswerMove(Action.SPLIT))
    assert [h.guess and h.guess.chosen for h in state.hands] == [Action.HIT, Action.SPLIT, Action.SPLIT]


def test_a_card_that_was_typed_and_is_seen_later_asks_nothing_twice(tested):
    tested.sees(seen(1, "10"), seen(2, "10", Zone.DEALER))
    tested.do(AddCard(6, Zone.PLAYER))
    assert tested.do(AnswerMove(Action.DOUBLE)).score == (0, 1)
    (hand,) = tested.sees(seen(3, "6")).hands
    assert [c.typed for c in hand.cards] == [False, False] and not hand.hidden


def test_nor_does_choosing_the_table_again(tested):
    deal(tested, ("10", "6"), "10")
    tested.do(AnswerMove(Action.DOUBLE))
    same = [replace(seen(n, label, zone), t=40.0 + n) for n, label, zone in (
        (1, "10", Zone.PLAYER), (2, "10", Zone.DEALER), (3, "6", Zone.PLAYER),
    )]  # fmt: skip
    (hand,) = tested.sees(*same, first_look=True).hands
    assert len(hand.cards) == 2 and not hand.hidden


def test_every_split_hand_is_a_question_of_its_own(play):
    rules = Rules(double_after_split=True)
    player = play(replace(TESTING, rules=rules))
    player.do(AddCard(8), AddCard(6), AddCard(8))
    state = player.do(
        ReportAction(Action.SPLIT), AddCard(3), AnswerMove(Action.DOUBLE), NextHand(), AddCard(3)
    )
    assert [c.label for c in state.hands[0].cards] == [c.label for c in state.hands[1].cards] == ["8", "3"]
    assert [h.hidden for h in state.hands] == [False, True]
    assert state.score == (2, 2)


def test_my_answer_is_what_is_logged_and_the_money_follows_the_cards(play, home):
    player = play(TESTING)
    sixteen(player)
    state = player.do(AnswerMove(Action.DOUBLE), AddCard(9, Zone.DEALER), StartNewRound())
    assert state.last_round.net == -state.last_round.stake  # 16 stood and lost; nothing was doubled
    assert state.decisions_logged == 1 and state.ev_lost > 0.4
    player.coach.close()
    (row,) = decisions(home)
    assert (row["chosen"], row["chosen_from"]) == ("double", "reported")


def test_my_answer_is_judged_by_the_cards_that_were_out_when_i_gave_it(play, home):
    player = play(TESTING)
    sixteen(player)
    state = player.do(AnswerMove(Action.STAND), *(AddCard(5, Zone.OTHER) for _ in range(6)))
    cost = state.hands[0].guess.cost
    state = player.do(AddCard(9, Zone.DEALER), StartNewRound())
    assert state.ev_lost == pytest.approx(cost) and cost > 0


def test_without_test_me_nothing_is_held_back(play):
    player = play()
    state = sixteen(player)
    assert not state.test_me and not state.hands[0].hidden
    state = player.do(AnswerMove(Action.HIT))
    assert state.hands[0].guess is None and state.score == (0, 0)


def test_the_menu_turns_test_me_on_and_off_and_it_is_remembered(play, home):
    player = play()
    assert player.do(AppCommand.TEST_ME).test_me
    sixteen(player)
    assert player.settled().hands[0].hidden
    player.files_written()
    assert load(paths.config_file()).ui.test_me
    state = player.do(AppCommand.TEST_ME)
    assert not state.test_me and not state.hands[0].hidden


def test_a_hand_whose_best_move_i_have_seen_is_not_asked_about(play, home):
    player = play()
    sixteen(player)
    state = player.do(AppCommand.TEST_ME)
    assert state.test_me and not state.hands[0].hidden
    assert not player.do(AddCard(5, Zone.OTHER)).hands[0].hidden  # still the same hand
    state = player.do(ReportAction(Action.STAND), AddCard(4, Zone.PLAYER))
    assert state.score == (0, 0), "that was a move and no answer"
    player.do(Undo(), Undo(), ReportAction(Action.HIT))
    state = player.do(AddCard(2, Zone.PLAYER))
    assert state.hands[0].hidden, "this is a new question"
    assert player.do(AnswerMove(Action.STAND)).score[1] == 1


def test_nor_after_a_short_look_at_it(play):
    player = play(TESTING)
    sixteen(player)
    assert player.settled().hands[0].hidden
    player.do(AppCommand.TEST_ME)
    assert not player.do(AppCommand.TEST_ME).hands[0].hidden


def test_what_was_in_view_when_i_turned_test_me_on_is_taken_as_done(play, home):
    """The best move has been on show, so a move that the cards do not show is taken to be that one."""
    eleven_against_6 = AddCard(6), AddCard(6), AddCard(5)
    player = play()
    player.do(*eleven_against_6)
    player.do(AppCommand.TEST_ME)
    player.do(AddCard(5, Zone.OTHER))  # the maths starts anew
    player.do(AddCard(10, Zone.PLAYER), AddCard(10, Zone.DEALER), AddCard(8, Zone.DEALER), StartNewRound())
    player.coach.close()
    assert [row["chosen"] for row in decisions(home)] == ["double"]


# -- the session report ------------------------------------------------------------------------------

#: 16 against a 6, which was hit, and the 20 then won: a mistake all the same.
A_LUCKY_MISTAKE = (
    AddCard(10), AddCard(6), AddCard(6), ReportAction(Action.HIT), AddCard(4), ReportAction(Action.STAND),
    AddCard(10, Zone.DEALER), AddCard(10, Zone.DEALER), StartNewRound(),
)  # fmt: skip


def report(player) -> ReportState:
    """What the report window shows."""
    player.settled()
    return player.coach.report.state


def sessions_on_file(player) -> list[dict]:
    player.files_written()
    return [json.loads(file.read_text()) for file in sorted(paths.sessions_dir().glob("*"))]


def test_every_round_is_known_by_its_bet_its_odds_and_its_mistakes(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE)
    (played,) = player.coach.money.played
    fresh = engine.next_round_edge(full_shoe(8), Rules())
    evs = engine.advise(HandQuery((10, 6), 6, without(10, 6, 6)), Rules()).evs
    assert (played.shoe, played.number, played.stake, played.net) == (1, 1, 10.0, 10.0)
    assert (played.edge, played.variance) == (fresh.edge, fresh.variance)
    assert (played.moves, played.mistakes) == (2, 1)
    assert played.ev_lost == pytest.approx(evs[Action.STAND] - evs[Action.HIT])


def test_the_odds_of_a_round_are_those_its_bet_was_made_by(watching):
    before = rich_shoe(watching)
    watching.sees(
        *(seen(3000 + n, "10", Zone.OTHER) for n in range(20)),
        *(seen(4000, "10"), seen(4001, "9"), seen(4002, "10", Zone.DEALER), seen(4003, "8", Zone.DEALER)),
    )
    (played,) = watching.coach.money.played
    assert before.edge.edge > 0.01
    assert (played.stake, played.edge) == (before.stake, before.edge.edge)


def test_a_table_cleared_and_dealt_at_once_has_the_odds_from_before_the_deal(watching):
    rich_shoe(watching)
    mine = (seen(3000, "10"), seen(3001, "9"), seen(3002, "10", Zone.DEALER), seen(3003, "8", Zone.DEALER))
    between = watching.sees(*mine)
    again = (seen(4001, "10"), seen(4002, "9"), seen(4003, "10", Zone.DEALER), seen(4004, "8", Zone.DEALER))
    watching.sees(NewRound(4000.0), *again)
    assert watching.coach.money.played[-1].edge == between.edge.edge


def test_what_i_said_when_tested_is_not_what_i_played(play):
    """The answer was wrong, and then the panel told. What the money follows is what was done at the table."""
    player = play(TESTING)
    state = player.do(AddCard(10), AddCard(6), AddCard(6), AnswerMove(Action.HIT))
    assert not state.hands[0].guess.right
    state = player.do(AddCard(10, Zone.DEALER), AddCard(10, Zone.DEALER), StartNewRound())
    assert state.decisions_logged == 1 and state.ev_lost > 0.1  # for the log it is a mistake
    (played,) = player.coach.money.played
    assert (played.moves, played.mistakes, played.ev_lost) == (1, 0, 0.0)


def test_a_round_that_turns_out_otherwise_changes_its_mistakes_too(play):
    player = play()
    player.do(AddCard(6), AddCard(6), AddCard(5))  # 11 against a 6, and the panel says to double
    player.do(AddCard(9), AddCard(10, Zone.DEALER), AddCard(7, Zone.DEALER), StartNewRound())
    assert [(r.moves, r.mistakes, r.net) for r in player.coach.money.played] == [(1, 0, 20.0)]
    player.do(SayMove(1, 0, Action.HIT))
    (played,) = player.coach.money.played
    assert (played.moves, played.mistakes, played.net) == (2, 1, 10.0) and played.ev_lost > 0.25


def test_the_report_opens_and_follows_the_game(play):
    player = play()
    assert player.coach.report is None
    player.coach.pad.hide()
    player.coach.panel.move(490, 10)  # there is room for the report on the left
    player.do(*A_WIN, AppCommand.REPORT)
    window = player.coach.report
    assert window.isVisible() and not window.frameGeometry().intersects(player.coach.panel.frameGeometry())
    first = report(player)
    assert (first.session.counted, first.session.result) == (1, 10.0)
    assert first.everything == first.session and first.earlier == ()
    assert first.started == pytest.approx(time.time(), abs=60)
    player.do(StartNewRound(), *A_WIN)
    assert report(player).session.result == 20.0


def test_a_report_that_was_closed_is_up_to_date_when_it_is_opened_again(play):
    player = play()
    player.do(*A_WIN, AppCommand.REPORT)
    window = player.coach.report
    window.move(50, 60)
    window.close()
    player.do(StartNewRound(), *A_WIN)
    shown = []
    window.render = lambda state, render=window.render: (shown.append(window.isVisible()), render(state))
    player.do(AppCommand.REPORT)
    assert player.coach.report is window and window.isVisible() and (window.x(), window.y()) == (50, 60)
    assert report(player).session.result == 20.0
    assert shown[0] is False  # so what was there before does not flash up


def test_nothing_is_drawn_anew_while_nothing_changes(play):
    player = play()
    player.do(*A_WIN, StartNewRound(), AppCommand.REPORT)
    player.files_written()
    player.settled()
    drawn = []
    player.coach.report.render = drawn.append
    player.do(AddCard(5, Zone.OTHER))
    assert drawn == []


def test_the_sessions_before_are_found_again(play):
    player = play()
    player.do(*A_WIN)
    player.coach.close()
    again = play()
    again.do(*A_WIN, StartNewRound(), *A_WIN, AppCommand.REPORT)
    again.qtbot.waitUntil(lambda: bool(report(again).earlier), timeout=5000)
    state = report(again)
    ((started, before),) = state.earlier
    assert before.result == 10.0 and started < state.started
    assert (state.session.counted, state.everything.counted, state.everything.result) == (2, 3, 30.0)
    assert len(sessions_on_file(again)) == 2


def test_a_round_taken_back_is_taken_out_of_the_file_too(play):
    player = play()
    assert sessions_on_file(player) == []  # nothing has been played
    player.do(*A_WIN)
    ((row,),) = (session["rounds"] for session in sessions_on_file(player))
    assert row[:4] == [1, 1, 10.0, 10.0]
    player.do(Undo())
    assert [session["rounds"] for session in sessions_on_file(player)] == [[]]


def test_the_bet_named_afterwards_is_on_file_at_once(play):
    player = play(ask_amount=told(40.0))
    player.do(*A_WIN)
    player.do(AppCommand.CHANGE_BET)
    ((row,),) = (session["rounds"] for session in sessions_on_file(player))
    assert row[2:4] == [40.0, 40.0]


def test_without_a_log_nothing_is_known_of_mistakes(play):
    player = play(AppConfig(learning=LearningConfig(log_decisions=False)))
    player.do(*A_LUCKY_MISTAKE, AppCommand.REPORT)
    session = report(player).session
    assert (session.moves, session.unjudged, session.result) == (0, 2, 10.0)


def test_moves_that_were_not_logged_are_counted_apart(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE)
    player.coach.apply(AppConfig(learning=LearningConfig(log_decisions=False)))
    player.do(*A_LUCKY_MISTAKE, AppCommand.REPORT)
    session = report(player).session
    assert (session.moves, session.mistakes, session.unjudged) == (2, 1, 2)
    player.coach.apply(AppConfig())
    player.do(*A_LUCKY_MISTAKE)
    session = report(player).session
    assert (session.moves, session.mistakes, session.unjudged) == (4, 2, 2)


def test_where_there_was_nothing_to_decide_no_move_is_missing(play):
    player = play(AppConfig(learning=LearningConfig(log_decisions=False)))
    player.do(AddCard(10), AddCard(6), AddCard(1), StartNewRound(), AppCommand.REPORT)
    session = report(player).session
    assert session.counted == 1 and (session.moves, session.unjudged) == (0, 0)


def test_moves_that_the_maths_could_not_judge_are_counted_apart(play):
    player = play()
    price = player.coach.brain.cost_of_moves
    player.coach.brain.cost_of_moves = lambda query: (
        Refusal("no answer") if len(query.cards) == 2 else price(query)
    )
    player.do(*A_LUCKY_MISTAKE, AppCommand.REPORT)
    session = report(player).session
    assert (session.moves, session.mistakes, session.unjudged) == (1, 0, 1)


def test_a_hit_that_the_log_takes_for_a_double_is_not_missing(play):
    """One card on 11 against a 6, typed in so fast that no move was advised."""
    player = play()
    player.do(
        AddCard(6), AddCard(6), AddCard(5), AddCard(9), SetTarget(Zone.DEALER), AddCard(10), AddCard(10)
    )
    player.do(StartNewRound(), AppCommand.REPORT)
    session = report(player).session
    assert (session.moves, session.mistakes, session.unjudged) == (1, 0, 0)


def test_a_move_that_could_not_be_judged_before_the_app_was_closed(play):
    """The maths is not ready any more when the last round ends."""
    player = play()
    player.coach.brain.cost_of_moves = lambda query: None
    player.do(*A_LUCKY_MISTAKE)
    player.coach.close()
    ((row,),) = (json.loads(file.read_text())["rounds"] for file in paths.sessions_dir().iterdir())
    assert PlayedRound(*row).moves == 0 and PlayedRound(*row).unjudged == 2


def test_what_keeps_a_file_from_being_saved_is_said_in_words(play, monkeypatch):
    """A path has no room on the panel, and the name of the user is in it. The log has all of it."""

    def refuse(config):
        raise PermissionError(
            13, "Permission denied", r"C:\Users\Pat\AppData\Local\BlackjackCoach\config.json"
        )

    player = play()
    monkeypatch.setattr(coach_module.settings, "save", refuse)
    player.do(AppCommand.TEST_ME)
    player.files_written()
    assert player.settled().status == "The settings could not be saved: Permission denied"


def test_rounds_that_cannot_be_written_down_are_mentioned(play, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(coach_module.Diary, "write", full)
    player = play()
    player.do(*A_WIN)
    player.files_written()
    player.qtbot.waitUntil(lambda: "could not be saved" in player.states[-1].status, timeout=3000)
    assert player.states[-1].level is Level.WARN


def test_the_game_goes_on_without_a_folder_for_the_rounds(play, home):
    (home / "sessions").write_text("a file of somebody else")
    player = play()
    state = player.do(*A_WIN)
    assert state.balance == 10_010
    player.files_written()
    player.qtbot.waitUntil(lambda: "could not be saved" in player.states[-1].status, timeout=3000)
    player.do(AppCommand.REPORT)
    assert report(player).session.counted == 1


def test_the_report_on_the_table_is_mentioned_like_the_panel(play):
    table = VisionConfig(calibration=replace(TABLE, region=Rect(0, 0, 400, 300)))
    player = play(AppConfig(ui=UiConfig(panel_pos=(450, 40)), vision=table), Mode.SCREEN)
    assert player.settled().status == ""
    player.do(AppCommand.REPORT)
    player.coach.report.move(20, 20)
    state = player.settled()
    assert state.level is Level.WARN and "covers part of the table" in state.status
    player.coach.report.close()
    player.qtbot.waitUntil(lambda: player.settled().status == "", timeout=3000)


def test_the_report_goes_when_the_app_does(play):
    player = play()
    player.do(AppCommand.REPORT)
    player.coach.close()
    assert not player.coach.report.isVisible()


# -- the review of the mistakes ----------------------------------------------------------------------


def review(player) -> ReviewState:
    """What the review shows once the log has answered."""
    player.settled()
    player.files_written()
    player.settled()
    return player.coach.review.state


def test_the_review_opens_and_follows_the_game(play):
    player = play()
    assert player.coach.review is None
    player.coach.pad.hide()
    player.coach.panel.move(490, 10)  # there is room for the review on the left
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    window = player.coach.review
    assert window.isVisible() and not window.frameGeometry().intersects(player.coach.panel.frameGeometry())
    first = review(player)
    assert first.everything == first.session and first.logging and not first.unreadable
    assert (first.session.decisions, first.session.best) == (2, 1)
    (habit,), (hand,) = first.session.habits, first.session.worst
    assert (habit.hand, habit.dealer_up, habit.chosen, habit.best, habit.times) == (
        "hard 16", 6, Action.HIT, Action.STAND, 1,
    )  # fmt: skip
    assert hand.cards == (10, 6) and hand.ev_loss == habit.ev_lost == player.states[-1].ev_lost
    player.do(*A_LUCKY_MISTAKE)
    (habit,) = review(player).session.habits
    assert habit.times == 2


def test_the_log_is_only_read_while_somebody_looks_and_only_when_it_has_changed(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE)
    asked, ask = [], player.coach._decisions.review
    player.coach._decisions.review = lambda *a, **k: (asked.append(k), ask(*a, **k))[1]
    player.do(AddCard(5, Zone.OTHER))
    player.files_written()
    assert asked == []
    player.do(AppCommand.REVIEW)
    assert review(player).session.decisions == 2 and len(asked) == 2
    player.do(AddCard(5, Zone.OTHER))
    player.files_written()
    assert len(asked) == 2
    player.coach.review.close()
    player.do(StartNewRound(), *A_LUCKY_MISTAKE)
    player.files_written()
    assert len(asked) == 2
    player.do(AppCommand.REVIEW)
    assert review(player).session.decisions == 4 and len(asked) == 4


def test_mistakes_of_the_sessions_before_are_in_the_review_too(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE)
    player.coach.close()
    again = play()
    again.do(AppCommand.REVIEW)
    state = review(again)
    assert state.session.decisions == 0 and state.session.habits == ()
    assert state.everything.decisions == 2 and len(state.everything.habits) == 1


def test_a_misread_round_is_taken_out_of_everything_that_is_known_of_mistakes(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    (hand,) = review(player).session.worst
    state = player.do(ForgetDecisions(hand.t, hand.shoe, hand.round))
    assert (state.decisions_logged, state.ev_lost) == (0, 0.0)
    after = review(player)
    assert after.everything.decisions == after.session.decisions == 0
    (played,) = player.coach.money.played
    assert (played.moves, played.mistakes, played.ev_lost, played.net) == (0, 0, 0.0, 10.0)
    assert played.unjudged == 2  # a mistake in it would count as luck
    ((row,),) = (session["rounds"] for session in sessions_on_file(player))
    assert PlayedRound(*row) == played
    player.do(ForgetDecisions(hand.t, hand.shoe, hand.round))  # once more changes nothing
    assert player.states[-1].decisions_logged == 0


def test_it_goes_also_when_it_was_put_right_while_the_review_showed_it(play):
    """The log has it under another time by now."""
    player = play()
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    (shown,) = review(player).session.worst
    third = player.states[-1].past[0].hands[0][2]
    player.do(CorrectCard(third.card_id, "3"))
    assert review(player).everything.decisions == 2
    player.do(ForgetDecisions(shown.t, shown.shoe, shown.round))
    assert review(player).everything.decisions == 0
    assert player.coach.money.played[0].unjudged == 2


def test_or_when_it_has_become_a_round_of_the_next_shoe(play):
    player = play(AppConfig(rules=Rules(decks=1, penetration=1.0)))
    player.do(SetTarget(Zone.OTHER), *[AddCard(5)] * 4, StartNewRound())
    player.do(AddCard(10), AddCard(5), AddCard(6), AddCard(4), StartNewRound(), AppCommand.REVIEW)
    (shown,) = review(player).session.worst
    assert (shown.shoe, shown.round) == (1, 2)
    player.do(AnswerShuffle(True))
    assert [(hand.shoe, hand.round) for hand in review(player).session.worst] == [(2, 1)]
    player.do(ForgetDecisions(shown.t, shown.shoe, shown.round))
    assert review(player).everything.decisions == 0


def test_but_not_a_round_that_was_entered_in_its_place(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    (shown,) = review(player).session.worst
    player.do(*[Undo()] * len(A_LUCKY_MISTAKE), *A_LUCKY_MISTAKE)
    (again,) = review(player).session.worst
    assert (again.shoe, again.round) == (shown.shoe, shown.round) and again.t != shown.t
    player.do(ForgetDecisions(shown.t, shown.shoe, shown.round))
    assert review(player).session.worst == (again,)


def test_a_misread_round_of_an_earlier_session_goes_alone(play):
    """Shoes and rounds are counted from every start of the app, so this session has a round of the same number."""
    player = play()
    player.do(*A_LUCKY_MISTAKE)
    player.coach.close()
    again = play()
    again.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    state = review(again)
    (old,) = (hand for hand in state.everything.worst if hand.t != state.session.worst[0].t)
    assert (old.shoe, old.round) == (state.session.worst[0].shoe, state.session.worst[0].round)
    shown = again.do(ForgetDecisions(old.t, old.shoe, old.round))
    assert shown.decisions_logged == 2
    after = review(again)
    assert after.session == state.session and after.everything == state.session
    assert again.coach.money.played[0].mistakes == 1


def test_the_window_itself_says_what_was_misread(play):
    player = play()
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    review(player)
    window = player.coach.review
    window.mistakes.habits[0].retry.click()
    window.practice.answer(Action.STAND)
    window.practice.say_misread()
    window.practice.say_misread()
    assert review(player).everything.decisions == 0


def test_without_a_log_the_review_says_so(play):
    player = play(AppConfig(learning=LearningConfig(log_decisions=False)))
    player.do(*A_LUCKY_MISTAKE, AppCommand.REVIEW)
    state = review(player)
    assert not state.logging and state.everything.decisions == 0
    player.coach.apply(AppConfig())
    assert review(player).logging


def test_a_log_that_cannot_be_read_is_mentioned_once(play):
    def damaged(*_, **__):
        raise sqlite3.OperationalError("disk I/O error")

    player = play()
    read, player.coach._decisions.review = player.coach._decisions.review, damaged
    player.do(AppCommand.REVIEW)
    assert review(player).unreadable
    assert player.states[-1].status == "The log could not be read: disk I/O error"
    player.coach._notice = None
    review(player)
    assert player.states[-1].status == ""  # it is not tried over and over
    player.coach._decisions.review = read
    player.do(AppCommand.REVIEW)
    assert not review(player).unreadable


def test_the_review_goes_when_the_app_does(play):
    player = play()
    player.do(AppCommand.REVIEW)
    player.coach.close()
    assert not player.coach.review.isVisible()


# -- something went wrong ----------------------------------------------------------------------------


def reported(player) -> dict[str, bytes]:
    """What is in the one file about a problem."""
    player.files_written()
    (path,) = paths.problems_dir().iterdir()
    with zipfile.ZipFile(path) as file:
        return {name: file.read(name) for name in file.namelist()}


def test_a_problem_goes_into_one_file_with_all_that_is_known(play):
    asked = []
    player = play(ask_text=lambda parent, question: asked.append(question) or "the 7 was a 2")
    player.do(AddCard(10), AddCard(7), AddCard(6))
    player.do(AppCommand.PROBLEM)
    files = reported(player)
    assert "the 7 was a 2" in files["problem.txt"].decode()
    panel = json.loads(files["panel.json"])
    assert panel["cards_seen"] == 3 and panel["hands"][0]["advice"]["best"] == "hit"
    told = [json.loads(line) for line in files["story.jsonl"].decode().splitlines()]
    assert [entry["what"]["value"] for entry in told if entry["how"] == "handle"] == [10, 7, 6]
    assert len(files["journal.txt"].decode().splitlines()) == 3
    (question,) = asked
    assert "What was wrong?" in question and str(paths.problems_dir()) in question


def test_the_pictures_of_the_table_are_in_it(watching):
    watching.coach._ask_text = lambda *_: "no card was seen"
    picture = np.random.default_rng(0).integers(0, 255, (50, 70, 3), np.uint8)
    watching.eyes.shots = (Snapshot(time.monotonic(), TABLE.region, picture),)
    watching.do(AppCommand.PROBLEM)
    files = reported(watching)
    assert np.array_equal(cv2.imdecode(np.frombuffer(files["table-01.png"], np.uint8), 1), picture)


def test_the_panel_is_in_it_as_it_looked(play):
    player = play(ask_text=lambda *_: "")
    player.do(AddCard(10), AppCommand.PROBLEM)
    shown = cv2.imdecode(np.frombuffer(reported(player)["panel.png"], np.uint8), 1)
    size = player.coach.panel.size() * player.coach.panel.devicePixelRatio()
    assert shown.shape[:2] == (size.height(), size.width()) and shown.std() > 5


def test_it_says_which_screens_there_are_and_where_the_windows_lie(play):
    player = play(ask_text=lambda *_: "")
    player.do(AppCommand.PROBLEM)
    text = reported(player)["problem.txt"].decode()
    screen = QApplication.primaryScreen().geometry()
    assert f"Screen 1: {screen.width()} x {screen.height()}" in text
    assert "SidePanel at" in text and "ManualPad at" in text


def test_what_counts_is_how_things_stood_when_the_user_said_it(watching):
    """They may think for a while about what to write, and the game goes on."""

    def slowly(*_):
        watching.eyes.shots = ()
        watching.eyes.saw.emit(Sighting((seen(2, "9"),), False))
        watching.coach._refresh()
        return "hm"

    watching.coach._ask_text = slowly
    watching.sees(seen(1, "5"))
    watching.eyes.shots = (Snapshot(time.monotonic(), TABLE.region, np.zeros((5, 5, 3), np.uint8)),)
    assert watching.do(AppCommand.PROBLEM).cards_seen == 2
    files = reported(watching)
    assert json.loads(files["panel.json"])["cards_seen"] == 1 and "table-01.png" in files


def test_the_panel_says_where_the_file_is(play, qtbot):
    player = play(ask_text=lambda *_: "")
    player.do(AppCommand.PROBLEM)
    player.files_written()
    (path,) = paths.problems_dir().iterdir()
    QApplication.processEvents()
    state = player.settled()
    assert state.status == f"Saved in the data folder, under problems: {path.name}"
    assert state.level is Level.OK


def test_the_panel_says_that_the_file_is_on_the_desktop(play, tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setattr(paths, "desktop", lambda: desktop)
    asked = []
    player = play(ask_text=lambda parent, question: asked.append(question) or "")
    player.do(AppCommand.PROBLEM)
    player.files_written()
    (path,) = desktop.iterdir()
    QApplication.processEvents()
    assert player.settled().status == f"Saved on your desktop: {path.name}"
    assert "on your desktop" in asked[0]


def test_whoever_closes_the_question_reports_nothing(play):
    player = play()
    before = player.states[-1].status
    player.do(AppCommand.PROBLEM)
    player.files_written()
    assert not [*paths.problems_dir().iterdir()] and player.settled().status == before


def test_a_report_that_cannot_be_written_is_mentioned(play, monkeypatch):
    def full(*_):
        raise OSError("no space left")

    monkeypatch.setattr(coach_module.problem, "save", full)
    player = play(ask_text=lambda *_: "")
    player.do(AppCommand.PROBLEM)
    player.files_written()
    QApplication.processEvents()
    assert player.settled().status == "The problem could not be saved: no space left"


def test_the_app_may_be_closed_while_it_asks_what_was_wrong(play):
    player = play(ask_text=lambda *_: player.coach.close() or "late")
    player.coach.handle(AppCommand.PROBLEM)
    assert not [*paths.problems_dir().iterdir()]


@pytest.mark.parametrize("sends", [True, False])
def test_the_user_says_in_words_what_was_wrong(qtbot, sends):
    parent = QWidget()
    qtbot.addWidget(parent)

    def answer():
        box = QApplication.activeModalWidget()
        box.findChild(QPlainTextEdit).setPlainText("the 3\nwas read as a 5")
        box.accept() if sends else box.reject()

    QTimer.singleShot(50, answer)
    said = coach_module.ask_text(parent, "What was wrong?")
    assert said == ("the 3\nwas read as a 5" if sends else None)

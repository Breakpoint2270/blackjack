"""What the brain remembers and asks for, first with workers that answer on demand, then with the real ones."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QObject, Signal

from blackjack_coach import engine, learning
from blackjack_coach.app import brain as brain_module
from blackjack_coach.app.brain import AboutHand, AboutNextRound, Brain, WarmUp
from blackjack_coach.app.workers import Refusal
from blackjack_coach.engine.strategy import basic_strategy
from blackjack_coach.interfaces import Advice, HandQuery, Rules, full_shoe


def without(*values: int) -> tuple[int, ...]:
    """A fresh shoe without these cards."""
    counts = list(full_shoe(8))
    for value in values:
        counts[value - 1] -= 1
    return tuple(counts)


SIXTEEN = HandQuery((10, 6), 10, without(10, 6, 10))
TWELVE = HandQuery((10, 2), 3, without(10, 2, 3))


class PatientWorker(QObject):
    """Answers when it is told to."""

    answered = Signal(object, object)

    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.name, self.questions, self.asked, self.closed = name, [], [], False

    def ask(self, question):
        if question not in self.questions:
            self.questions.append(question)
            self.asked.append(question)

    def ask_instead(self, question):
        self.questions = [q for q in self.questions if q == question]
        self.ask(question)

    def answer(self, value=None):
        question = self.questions.pop(0)
        try:
            self.answered.emit(question, value if value is not None else question.answer())
        except ValueError as problem:
            self.answered.emit(question, Refusal(str(problem)))

    def close(self):
        self.closed = True


@pytest.fixture
def patient(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(brain_module, "Worker", PatientWorker)
    brain = Brain(tmp_path)
    brain.start(Rules())
    brain.hands, brain.rounds = brain._hands, brain._rounds
    for worker in (brain.hands, brain.rounds):
        assert isinstance(worker.questions[0], WarmUp)
        worker.answer(True)
    return brain


def test_it_is_ready_when_the_process_for_hands_is(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(brain_module, "Worker", PatientWorker)
    brain = Brain(tmp_path)
    brain.start(Rules())
    brain._rounds.answer(True)
    assert not brain.ready
    with qtbot.waitSignal(brain.news):
        brain._hands.answer(True)
    assert brain.ready


def test_a_new_question_is_passed_on_once_and_the_answer_is_remembered(qtbot, patient):
    assert patient.about_hand(SIXTEEN) is None
    assert patient.about_hand(SIXTEEN) is None
    assert len(patient.hands.questions) == 1
    with qtbot.waitSignal(patient.news):
        patient.hands.answer()
    assert patient.about_hand(SIXTEEN).evs == engine.advise(SIXTEEN, Rules()).evs
    assert len(patient.hands.asked) == 2  # the warm-up and this one


def test_an_answer_belongs_to_exactly_one_hand_and_shoe(qtbot, patient):
    patient.about_hand(SIXTEEN)
    patient.hands.answer()
    assert patient.about_hand(replace(SIXTEEN, unseen=without(10, 6, 10, 5))) is None
    patient.use_rules(Rules(hit_soft_17=True))
    assert patient.about_hand(SIXTEEN) is None


def test_only_the_latest_question_about_the_next_round_counts(qtbot, patient):
    for value in (1, 2, 3, 4):
        assert patient.about_next_round(without(value)) is None
    assert patient.rounds.questions == [AboutNextRound(without(4), Rules())]


def test_too_few_cards_are_a_reason_and_no_crash(qtbot, patient):
    few = HandQuery((10, 6), 10, (0, 0, 1, 0, 0, 1, 0, 0, 0, 0))
    patient.about_hand(few)
    patient.hands.answer()
    answer = patient.about_hand(few)
    assert isinstance(answer, Refusal) and answer.reason


def test_a_failure_is_not_the_answer_to_a_hand(qtbot, patient):
    """It is said, but the hand is worked out as soon as the process answers again."""
    failure = Refusal("The calculation stopped unexpectedly.", passing=True)
    patient.about_hand(SIXTEEN)
    patient.hands.answer(failure)
    for _ in range(3):
        assert patient.about_hand(SIXTEEN) == failure
    assert patient.hands.asked[1:] == [AboutHand(SIXTEEN, Rules(), patient._models)], "not again and again"
    patient.about_next_round(without(5))
    patient.rounds.answer("edge")
    assert patient.about_hand(SIXTEEN) == failure, "that was the other process"
    patient.about_hand(TWELVE)
    patient.hands.answer()
    assert patient.about_hand(SIXTEEN) is None
    patient.hands.answer()
    assert isinstance(patient.about_hand(SIXTEEN), Advice)


def test_moves_are_always_judged_by_the_exact_engine(qtbot, patient, tmp_path):
    """Even if a trained challenger gives the advice."""
    exact = engine.advise(TWELVE, Rules())
    patient.about_hand(TWELVE)
    patient.hands.answer(replace(exact, source="challenger"))
    assert patient.about_hand(TWELVE).source == "challenger"
    assert patient.cost_of_moves(TWELVE) is None
    assert patient.hands.questions == [AboutHand(TWELVE, Rules(), None)]
    patient.hands.answer()
    assert patient.cost_of_moves(TWELVE).source == "engine"


def test_old_answers_are_forgotten_at_some_point(qtbot, patient, monkeypatch):
    monkeypatch.setattr(brain_module, "_MEMORY", 3)
    for value in range(1, 6):
        patient.about_next_round(without(value))
        patient.rounds.answer("edge")
    assert len(patient._known) == 3
    assert patient.about_next_round(without(5)) == "edge"


def test_the_real_processes_say_what_the_engine_says(qtbot, tmp_path):
    brain = Brain(tmp_path)
    try:
        brain.start(Rules())
        qtbot.waitUntil(lambda: brain.ready, timeout=60_000)
        brain.about_hand(SIXTEEN)
        brain.about_next_round(without(5, 5, 6))
        qtbot.waitUntil(lambda: isinstance(brain.about_hand(SIXTEEN), Advice), timeout=5_000)
        assert brain.about_hand(SIXTEEN).evs == engine.advise(SIXTEEN, Rules()).evs
        qtbot.waitUntil(lambda: brain.about_next_round(without(5, 5, 6)) is not None, timeout=60_000)
        expected = engine.next_round_edge(without(5, 5, 6), Rules())
        assert brain.about_next_round(without(5, 5, 6)).edge == pytest.approx(expected.edge, abs=1e-12)
    finally:
        brain.close()


#: What Windows says when Smart App Control does not let a library's file be loaded.
BLOCKED = (
    "DLL load failed while importing _datasets_pair: An Application Control policy has blocked this file."
)


def test_the_advice_does_not_need_the_library_that_trains_the_challenger(qtbot, tmp_path, monkeypatch):
    """Every hand failed on a Windows PC that blocks scikit-learn, though there was no challenger to ask."""
    (tmp_path / "blocked" / "sklearn").mkdir(parents=True)
    (tmp_path / "blocked" / "sklearn" / "__init__.py").write_text(f"raise ImportError({BLOCKED!r})\n")
    monkeypatch.syspath_prepend(str(tmp_path / "blocked"))  # the processes get the same list of places
    brain = Brain(tmp_path / "models")
    try:
        brain.start(Rules())
        qtbot.waitUntil(lambda: brain.ready, timeout=60_000)
        qtbot.waitUntil(lambda: brain.about_hand(SIXTEEN) is not None, timeout=10_000)
        assert isinstance(brain.about_hand(SIXTEEN), Advice), brain.about_hand(SIXTEEN).details
    finally:
        brain.close()


@pytest.fixture
def no_memory_of_challengers():
    brain_module._challenger.cache_clear()
    yield
    brain_module._challenger.cache_clear()


def test_a_challenger_that_cannot_be_loaded_leaves_the_advice_to_the_engine(
    tmp_path, monkeypatch, caplog, no_memory_of_challengers
):
    tried = []

    def cannot(folder, rules):
        tried.append(folder)
        raise ImportError(BLOCKED)

    monkeypatch.setattr(learning, "load_advisor", cannot)
    assert WarmUp(Rules(), tmp_path).answer()
    for query in (SIXTEEN, TWELVE):
        assert AboutHand(query, Rules(), tmp_path).answer().evs == engine.advise(query, Rules()).evs
    assert tried == [tmp_path], "once is enough"
    assert "challenger" in caplog.text and BLOCKED in caplog.text


def test_the_advice_says_what_basic_strategy_would_do(tmp_path):
    rules = Rules(decks=6, hit_soft_17=True, surrender="late")
    assert WarmUp(rules).answer()
    answer = AboutHand(SIXTEEN, rules).answer()
    assert answer.basic is basic_strategy(rules).choose(SIXTEEN)
    assert answer.basic in answer.evs

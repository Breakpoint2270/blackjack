"""Questions to another process: answered in order, lost only when the process dies, and never in the way."""

import os
import time
from dataclasses import dataclass

import pytest

from blackjack_coach.app.workers import Refusal, Worker


@dataclass(frozen=True)
class Double:
    number: int

    def answer(self):
        return 2 * self.number


@dataclass(frozen=True)
class Nap:
    seconds: float

    def answer(self):
        time.sleep(self.seconds)
        return "awake"


@dataclass(frozen=True)
class Which:
    """Tells which process answers."""

    number: int = 0

    def answer(self):
        return os.getpid()


@dataclass(frozen=True)
class SayNo:
    def answer(self):
        raise ValueError("Only 3 cards left.")


@dataclass(frozen=True)
class Stumble:
    def answer(self):
        return 1 / 0


@dataclass(frozen=True)
class Die:
    number: int = 0

    def answer(self):
        os._exit(7)


@pytest.fixture
def worker(qtbot):
    worker = Worker("test")
    worker.heard = []
    worker.answered.connect(lambda question, answer: worker.heard.append((question, answer)))
    yield worker
    worker.close()


def wait_for(qtbot, worker, number: int) -> list:
    qtbot.waitUntil(lambda: len(worker.heard) >= number, timeout=20_000)
    assert worker.idle
    return worker.heard


def test_questions_are_answered_in_order_by_another_process(qtbot, worker):
    for question in (Double(1), Double(2), Which()):
        worker.ask(question)
    first, second, third = wait_for(qtbot, worker, 3)
    assert (first, second) == ((Double(1), 2), (Double(2), 4))
    assert third[1] != os.getpid()


def test_asking_does_not_wait(qtbot, worker):
    began = time.perf_counter()
    worker.ask(Nap(0.5))
    worker.ask(Double(1))
    assert time.perf_counter() - began < 0.2
    assert not worker.heard and not worker.idle


def test_the_same_question_is_asked_once(qtbot, worker):
    for _ in range(5):
        worker.ask(Nap(0.1))
        worker.ask(Double(3))
    assert wait_for(qtbot, worker, 2) == [(Nap(0.1), "awake"), (Double(3), 6)]


def test_a_newer_question_takes_the_place_of_those_that_wait(qtbot, worker):
    worker.ask(Nap(0.2))
    for number in range(5):
        worker.ask_instead(Double(number))
    assert wait_for(qtbot, worker, 2) == [(Nap(0.2), "awake"), (Double(4), 8)]


def test_a_question_without_an_answer_gives_the_reason(qtbot, worker):
    worker.ask(SayNo())
    worker.ask(Stumble())
    (_, no), (_, stumbled) = wait_for(qtbot, worker, 2)
    assert no == Refusal("Only 3 cards left.")
    assert stumbled.reason and "ZeroDivisionError" in stumbled.details


def test_a_process_that_dies_is_replaced(qtbot, worker):
    for question in (Which(1), Die(), Which(2)):
        worker.ask(question)
    first, died, second = wait_for(qtbot, worker, 3)
    assert isinstance(died[1], Refusal) and died[0] == Die()
    assert isinstance(second[1], int) and second[1] != first[1]


def test_a_process_that_keeps_dying_is_given_up(qtbot, worker):
    for number in range(5):
        worker.ask(Die(number))
    answers = [answer for _, answer in wait_for(qtbot, worker, 5)]
    assert all(isinstance(a, Refusal) for a in answers)
    assert "restart the app" in answers[-1].reason and "restart the app" not in answers[0].reason


def test_closing_does_not_wait_for_an_answer(qtbot, worker):
    worker.ask(Double(1))
    wait_for(qtbot, worker, 1)
    worker.ask(Nap(30))
    process = worker._process
    began = time.perf_counter()
    worker.close()
    assert time.perf_counter() - began < 1.5
    assert not process.is_alive()
    worker.ask(Double(2))
    qtbot.wait(100)
    assert len(worker.heard) == 1

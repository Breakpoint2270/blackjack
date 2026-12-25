"""Work that would make the window wait, done in a process of its own.

A ``Worker`` is one process that answers one question after the other. The window asks and goes on; when the
answer is there, a signal tells. A question that nobody needs any more can be replaced before it is started.
If the process dies, a new one is started, which gets the same question once more.

Everything a ``Worker`` remembers is only touched on the window's thread, so there is nothing to lock. A thread
that does nothing but wait for answers hands them over through a signal.
"""

from __future__ import annotations

import logging
import multiprocessing
import signal
import threading
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Protocol

from PySide6.QtCore import QObject, Qt, Signal

log = logging.getLogger(__name__)

#: A process that dies so many times in a row, without a single answer, is not started again.
_MOST_CRASHES = 4


class Question(Protocol):
    """Can be sent to another process, where ``answer`` is called, and can be the key of a dictionary."""

    def answer(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class Refusal:
    """There is no answer. ``reason`` is a sentence for the user."""

    reason: str
    #: What went wrong, for the log file. Empty if the question simply has no answer.
    details: str = ""
    #: It has nothing to do with the question, so later there may be an answer.
    passing: bool = False


class Worker(QObject):
    """One process. ``start`` it early: it takes a moment until it can answer."""

    #: (question, answer or ``Refusal``)
    answered = Signal(object, object)
    #: From the listening thread: (number of the process, answer). ``_Gone`` when the process has ended.
    _heard = Signal(int, object)

    def __init__(self, name: str, parent: QObject | None = None, *, tries: int = 2) -> None:
        """If the process dies, it is asked the same again until it has had so many ``tries``."""
        super().__init__(parent)
        self._name = name
        self._tries, self._tried = tries, 0
        self._waiting: dict[Question, None] = {}
        self._asked: Question | None = None
        self._process: Any = None
        self._pipe: Connection | None = None
        self._listener: threading.Thread | None = None
        self._number = 0  # of the process that is running now
        self._crashes = 0
        self._closed = False
        self._heard.connect(self._hear, Qt.ConnectionType.QueuedConnection)

    @property
    def idle(self) -> bool:
        return self._asked is None and not self._waiting

    def ask(self, question: Question) -> None:
        """Queue a question, unless it is already on its way."""
        if self._closed or question == self._asked or question in self._waiting:
            return
        self._waiting[question] = None
        self._next()

    def ask_instead(self, question: Question) -> None:
        """Queue a question in place of all that wait. The one being worked on is finished."""
        self._waiting = {q: None for q in self._waiting if q == question}
        self.ask(question)

    def close(self) -> None:
        """Stop the process at once, whatever it is doing."""
        self._closed = True
        self._waiting.clear()
        self._asked = None
        if self._process is not None:
            self._process.terminate()  # its end of the pipe closes, which ends the listener too
            self._listener.join(2.0)
            self._process.join(2.0)
            self._process = self._pipe = self._listener = None

    # .. on the window's thread ..

    def _next(self) -> None:
        if self._asked is not None or not self._waiting:
            return
        self._asked = next(iter(self._waiting))
        del self._waiting[self._asked]
        self._tried = 0
        self._send()

    def _send(self) -> None:
        self._tried += 1
        if self._crashes >= _MOST_CRASHES:
            # Not at once, because whoever asks does not expect the answer in the middle of the question.
            self._heard.emit(self._number, Refusal("The calculation keeps failing. Please restart the app."))
            return
        try:
            if self._pipe is None:
                self._open()
            self._pipe.send(self._asked)
        except OSError as problem:  # the process has just died, or cannot be started
            log.warning("%s: %s", self._name, problem)
            self._heard.emit(self._number, _Gone())

    def _open(self) -> None:
        context = multiprocessing.get_context("spawn")
        ours, theirs = context.Pipe()
        process = context.Process(target=serve, args=(theirs,), name=self._name, daemon=True)
        process.start()
        theirs.close()  # now the process holds the only other end, and the pipe closes when it ends
        self._number += 1
        self._process, self._pipe = process, ours
        self._listener = threading.Thread(
            target=self._listen, args=(ours, self._number), name=f"{self._name} answers", daemon=True
        )
        self._listener.start()

    def _hear(self, number: int, answer: Any) -> None:
        if self._closed or number != self._number:
            return
        if isinstance(answer, _Gone):
            if self._process is not None:
                self._process.join(1.0)
                log.error("%s stopped, exit code %s", self._name, self._process.exitcode)
            self._process = self._pipe = self._listener = None
            self._crashes += 1
            if self._asked is not None and self._tried < self._tries:
                self._send()
                return
            answer = Refusal("The calculation stopped unexpectedly.", passing=True)
        elif not isinstance(answer, Refusal):
            self._crashes = 0
        elif answer.details:
            log.error("%s could not answer %r:\n%s", self._name, self._asked, answer.details)
        question, self._asked = self._asked, None
        if question is not None:
            self.answered.emit(question, answer)
        self._next()

    # .. on the listening thread ..

    def _listen(self, pipe: Connection, number: int) -> None:
        while True:
            try:
                answer = pipe.recv()
            except (EOFError, OSError):
                answer = _Gone()
            try:
                self._heard.emit(number, answer)
            except RuntimeError:  # the app is quitting and this object is no more
                return
            if isinstance(answer, _Gone):
                pipe.close()
                return


class _Gone:
    """The process has ended."""


def serve(pipe: Connection) -> None:
    """What the process does: answer questions until the app closes the pipe or is gone itself."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C in a terminal is meant for the app
    while True:
        try:
            question = pipe.recv()
        except (EOFError, OSError):
            return
        answer: Any
        try:
            answer = question.answer()
        except ValueError as refusal:  # by agreement a sentence for the user
            answer = Refusal(str(refusal))
        except Exception:
            reason = "The calculation failed. Details are in the log file."
            answer = Refusal(reason, traceback.format_exc(), passing=True)
        try:
            pipe.send(answer)
        except OSError:
            return

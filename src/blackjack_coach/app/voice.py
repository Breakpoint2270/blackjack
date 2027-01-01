"""Says the best move aloud, for somebody who looks at the cards and not at the panel.

It says what the panel shows, as soon as the panel shows it, and once for every hand of cards: the move, "take
insurance" before it, or "check the card" if the move hangs on one that the app is not sure about. In test me that is
after the answer. The recordings are part of the app, so it needs neither the internet nor another program.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from ..interfaces import PanelState
from ..ui.wording import AdviceMemory, Call, active_number, call_for, insurance_line

log = logging.getLogger(__name__)

RECORDINGS = Path(__file__).with_name("recordings")
_CHECK, _INSURANCE, _HELLO = "check", "insurance", "hello"  # the others have the names of the moves

#: Plays a recording and returns at its end.
type Player = Callable[[Path], None]


def system_player() -> Player | None:
    """What this computer offers for playing a sound without another program. None: nothing."""
    try:
        import winsound
    except ImportError:  # only Windows has it
        return None
    return lambda recording: winsound.PlaySound(
        str(recording), winsound.SND_FILENAME | winsound.SND_NODEFAULT
    )


class Voice:
    """Speaks on a thread of its own, so that nobody waits for it. What is new takes the place of everything that has
    not been said yet."""

    def __init__(self, play: Player | None, complain: Callable[[str], None] = log.warning) -> None:
        self._play, self._complain = play, complain
        self._complained = False
        self._memory = AdviceMemory()
        self._about: tuple[int, ...] = ()  # the cards about which something was said last
        self._said: tuple[str, ...] = ()
        self._news = threading.Condition()
        self._words: tuple[str, ...] = ()  # still to be said
        self._speaking = self._closed = False
        self._thread: threading.Thread | None = None

    @property
    def possible(self) -> bool:
        return self._play is not None

    def follow(self, state: PanelState) -> None:
        """Say what is new about the hand that is being played."""
        self._memory.update(state)
        if not state.voice:
            return
        call = call_for(state, self._memory)
        if call.action is None:  # the hand is over, or there is another card
            if self._said:
                self._about = self._said = ()
                self._say(())
            return
        hand = state.hands[active_number(state)]
        about = tuple(card.card_id for card in (*hand.cards, *state.dealer[:1]))
        if about != self._about:
            self._about, self._said = about, ()
        words = _words(call, state)
        insure = _INSURANCE in words and _INSURANCE not in self._said
        if not call.stale and (insure or words[-1:] != self._said[-1:]):
            self._said = words
            self._say(words)

    def hello(self) -> None:
        """It has been switched on. So everybody can hear that it works, and how loud it is."""
        self._about = self._said = ()
        self._complained = False
        self._say((_HELLO,))

    def wait(self, timeout: float) -> bool:
        """Until everything has been said, for the tests."""
        with self._news:
            return self._news.wait_for(lambda: self._closed or not (self._words or self._speaking), timeout)

    def close(self) -> None:
        with self._news:
            self._closed, self._words = True, ()
            self._news.notify_all()

    # .. speaking ..

    def _say(self, words: tuple[str, ...]) -> None:
        if self._play is None or self._closed:
            return
        with self._news:
            self._words = words
            self._news.notify_all()
        if words and self._thread is None:
            self._thread = threading.Thread(target=self._speak, name="voice", daemon=True)
            self._thread.start()

    def _speak(self) -> None:
        while True:
            with self._news:
                self._speaking = False
                self._news.notify_all()
                self._news.wait_for(lambda: self._words or self._closed)
                if self._closed:
                    return
                word, *rest = self._words
                self._words, self._speaking = tuple(rest), True
            try:
                self._play(RECORDINGS / f"{word}.wav")
            except (OSError, RuntimeError) as problem:  # no loudspeaker, or another program does not share it
                log.warning("%r cannot be said: %s", word, problem)
                if not self._complained:
                    self._complained = True
                    self._complain("The move cannot be said aloud. Is there a loudspeaker?")


def _words(call: Call, state: PanelState) -> tuple[str, ...]:
    if call.doubtful:
        return (_CHECK,)
    line = insurance_line(state.hands[active_number(state)].advice)
    first = (_INSURANCE,) if line is not None and line.take else ()
    return (*first, call.action.value)

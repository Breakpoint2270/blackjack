"""The best move, said aloud: what is said, when, and that it never holds anything up."""

import threading
import wave
from dataclasses import replace

import numpy as np
import pytest

from blackjack_coach.app.voice import RECORDINGS, Voice, system_player
from blackjack_coach.interfaces import Action, CardView, PanelState, RoundView
from blackjack_coach.ui.samples import panel_samples

SAMPLES = panel_samples()


class Loudspeaker:
    """Plays nothing, but remembers what it was given. With ``hold`` it takes its time over each recording."""

    def __init__(self):
        self.heard = []
        self.began = threading.Semaphore(0)
        self.may_end = threading.Event()
        self.may_end.set()

    def __call__(self, recording):
        assert recording.is_file()
        self.heard.append(recording.stem)
        self.began.release()
        assert self.may_end.wait(5)


@pytest.fixture
def speaker():
    return Loudspeaker()


@pytest.fixture
def voice(speaker):
    made = Voice(speaker)
    yield made
    speaker.may_end.set()
    made.close()


def on(name: str, **more) -> PanelState:
    return replace(SAMPLES[name], voice=True, **more)


def heard(voice, speaker) -> list[str]:
    voice.wait(5)
    return speaker.heard


@pytest.mark.parametrize(
    ("sample", "words"),
    [
        ("stand", ["stand"]),
        ("soft-hit", ["hit"]),
        ("double", ["double"]),
        ("split", ["split"]),
        ("insurance-good", ["insurance", "stand"]),
        ("insurance-bad", ["stand"]),
        ("question", ["check"]),
        ("total-question", ["check"]),
        ("shuffle-question", ["stand"]),
        ("test-me", []),
        ("test-me-answered", ["stand"]),
        ("thinking", []),
        ("paused", []),
        ("blackjack", []),
        ("bust", []),
        ("idle-screen", []),
        ("sitting-out", []),
        ("waiting-screen", []),
    ],
)
def test_it_says_what_the_panel_says(voice, speaker, sample, words):
    voice.follow(on(sample))
    assert heard(voice, speaker) == words


def test_surrender(voice, speaker):
    state = on("five-options")
    (hand,) = state.hands
    advice = replace(hand.advice, best=Action.SURRENDER)
    voice.follow(replace(state, hands=(replace(hand, advice=advice),)))
    assert heard(voice, speaker) == ["surrender"]


@pytest.mark.parametrize("switch", [False, None])
def test_it_is_silent_unless_it_is_switched_on(voice, speaker, switch):
    voice.follow(replace(SAMPLES["stand"], voice=switch))
    assert heard(voice, speaker) == []


def test_every_hand_once(voice, speaker):
    """The panel is drawn anew whenever anything changes, for instance when somebody else gets a card."""
    state = on("stand")
    for n in range(5):
        voice.follow(replace(state, version=n, running_count=n))
    assert heard(voice, speaker) == ["stand"]


def with_cards(state: PanelState, *cards: CardView, best: Action) -> PanelState:
    (hand,) = state.hands
    return replace(state, hands=(replace(hand, cards=cards, advice=replace(hand.advice, best=best)),))


def test_a_table_that_was_found_again_is_no_news(voice, speaker):
    """Its cards have new numbers then, and they are the same cards."""

    def numbered(cards):
        return tuple(replace(card, card_id=card.card_id + 100) for card in cards)

    state = on("stand")
    hands = tuple(replace(hand, cards=numbered(hand.cards)) for hand in state.hands)
    found_again = replace(state, hands=hands, dealer=numbered(state.dealer))
    voice.follow(state)
    assert heard(voice, speaker) == ["stand"]
    voice.follow(found_again)
    assert heard(voice, speaker) == ["stand"]
    over = RoundView(number=7, dealer=(), hands=(), others=())
    voice.follow(replace(state, past=(over, *state.past)))
    assert heard(voice, speaker) == ["stand", "stand"], "the next round, with cards that look the same"


def test_another_card_is_another_question(voice, speaker):
    state = on("stand")
    one, two = state.hands[0].cards
    three = replace(two, card_id=99, label="2")
    voice.follow(with_cards(state, one, two, best=Action.HIT))
    assert heard(voice, speaker) == ["hit"]
    voice.follow(with_cards(state, one, two, three, best=Action.HIT))
    assert heard(voice, speaker) == ["hit", "hit"]


def test_if_the_best_move_changes_it_says_so(voice, speaker):
    """A card is corrected, or one that somebody else gets tips the scales."""
    state = on("stand")
    cards = state.hands[0].cards
    for best in (Action.STAND, Action.HIT, Action.HIT, Action.STAND):
        voice.follow(with_cards(state, *cards, best=best))
        voice.wait(5)
    assert speaker.heard == ["stand", "hit", "stand"]


def test_after_the_card_is_checked_it_says_the_move(voice, speaker):
    voice.follow(on("question"))
    voice.wait(5)
    hand, dealer = SAMPLES["question"].hands[0], SAMPLES["question"].dealer
    cards = tuple(replace(card, unsure=False) for card in hand.cards)
    checked = on("question", question=None, hands=(replace(hand, cards=cards),), dealer=dealer)
    voice.follow(checked)
    assert heard(voice, speaker) == ["check", "stand"]


def test_every_hand_of_a_split(voice, speaker):
    state = on("two-hands")
    for active in (0, 1, 0):
        voice.follow(replace(state, active_hand=active))
        voice.wait(5)
    assert len(speaker.heard) == 3


def test_what_is_over_is_not_said_any_more(voice, speaker):
    """While it says something about insurance the next card comes, or the hand is over."""
    speaker.may_end.clear()
    voice.follow(on("insurance-good"))
    assert speaker.began.acquire(timeout=5)
    voice.follow(on("stand"))
    voice.follow(on("double"))
    speaker.may_end.set()
    assert heard(voice, speaker) == ["insurance", "double"]
    speaker.may_end.clear()
    voice.follow(on("insurance-good"))
    assert speaker.began.acquire(timeout=5) and speaker.began.acquire(timeout=5)
    voice.follow(on("bust"))
    speaker.may_end.set()
    assert heard(voice, speaker) == ["insurance", "double", "insurance"]


def test_switched_off_it_is_silent_at_once(voice, speaker):
    speaker.may_end.clear()
    voice.follow(on("insurance-good"))
    assert speaker.began.acquire(timeout=5)
    voice.follow(replace(SAMPLES["insurance-good"], voice=False))
    speaker.may_end.set()
    assert heard(voice, speaker) == ["insurance"], "what has begun is said to its end"


def test_nobody_waits_for_it(voice, speaker):
    speaker.may_end.clear()
    for name in ("stand", "double", "soft-hit"):
        voice.follow(on(name))  # returns at once, or the test would stand still here
    speaker.may_end.set()
    assert heard(voice, speaker)[-1] == "hit"


def test_it_introduces_itself_when_it_is_switched_on(voice, speaker):
    voice.hello()
    assert heard(voice, speaker) == ["hello"]


def test_without_a_sound_card_it_says_so_once():
    complaints = []

    def broken(recording):
        raise RuntimeError("Failed to play sound")

    voice = Voice(broken, complaints.append)
    for name in ("stand", "double", "soft-hit"):
        voice.follow(on(name))
        voice.wait(5)
    voice.close()
    assert complaints == ["The move cannot be said aloud. Is there a loudspeaker?"]


def test_where_nothing_can_be_played_it_is_not_offered():
    voice = Voice(None)
    assert not voice.possible
    voice.follow(on("stand"))
    voice.hello()
    assert voice.wait(1)
    voice.close()


def test_the_systems_own_player():
    """Python can play sounds by itself on Windows only, and the app starts no other programs."""
    import sys

    assert (system_player() is not None) == (sys.platform == "win32")


def test_it_plays_to_the_end_and_makes_no_other_noise(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    winsound = SimpleNamespace(SND_FILENAME=0x20000, SND_NODEFAULT=2, PlaySound=lambda *a: calls.append(a))
    monkeypatch.setitem(sys.modules, "winsound", winsound)
    system_player()(RECORDINGS / "hit.wav")
    assert calls == [(str(RECORDINGS / "hit.wav"), 0x20002)]


def test_it_can_be_closed_in_the_middle_of_a_word(speaker):
    voice = Voice(speaker)
    speaker.may_end.clear()
    voice.follow(on("insurance-good"))
    assert speaker.began.acquire(timeout=5)
    voice.close()
    speaker.may_end.set()
    assert voice.wait(5)
    voice.follow(on("double"))
    assert voice.wait(1) and speaker.heard == ["insurance"]


@pytest.mark.parametrize(
    "name", ["hit", "stand", "double", "split", "surrender", "insurance", "check", "hello"]
)
def test_the_recordings(name):
    with wave.open(str(RECORDINGS / f"{name}.wav")) as file:
        rate, frames = file.getframerate(), file.getnframes()
        assert (file.getnchannels(), file.getsampwidth(), rate) == (1, 2, 22_050)
        sound = np.frombuffer(file.readframes(frames), "<i2") / 32768
    assert 0.4 < frames / rate < 1.6
    begins = np.flatnonzero(np.abs(sound) > 0.02)[0] / rate
    assert 0.1 < begins < 0.35, "a loudspeaker may swallow the beginning, and nobody wants to wait"
    assert 0.25 < np.abs(sound).max() < 0.9
    loud = np.abs(sound) > 0.03
    assert 0.06 < np.sqrt(np.mean(sound[loud] ** 2)) < 0.2, "all of them are about equally loud"

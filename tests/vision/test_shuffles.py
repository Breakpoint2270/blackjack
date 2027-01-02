"""Shuffles: the words that announce one, when an announcement counts, and looks that the user has taught."""

import random

import numpy as np
import pytest

from blackjack_coach import paths
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    FACE_LABELS,
    Calibration,
    CardSeen,
    NewRound,
    Rect,
    Rules,
    ShuffleSeen,
)
from blackjack_coach.vision import TableWatcher, words
from blackjack_coach.vision.evaluate import calibration_of
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.timeline import BET_TEXTS, RESULT_TEXTS, SHUFFLE_TEXTS
from blackjack_coach.vision.replay import shoes_to_play
from blackjack_coach.vision.shuffles import _where_different
from blackjack_coach.vision.taught import TaughtShuffles
from blackjack_coach.vision.words import LABELS, SIZE, find_words, shuffle_phrases

from ..left_open import left_open
from .felt import WHITE, Felt

DARK = (20, 20, 26)
FONTS = ("Liberation Sans", "DejaVu Serif", "Liberation Mono")
OTHERS = (*BET_TEXTS, *(text for texts in RESULT_TEXTS.values() for text in texts), "Insurance?", "Show hints",
          "New player", "Dealer must stand on all 17s", "Last hand", "Balance 1,250", "Show me", "Shop", "Hustle")  # fmt: skip


# -- Words. --


def sign(text: str, family: str = FONTS[0], size: int = 30, **style) -> np.ndarray:
    return Felt(640, 120).panel(text, 20, 25, 600, 70, size=size, family=family, **style).picture()


def certainty(picture: np.ndarray) -> float:
    return max((p.confidence for p in shuffle_phrases(picture, words.built_in())), default=0.0)


@pytest.mark.parametrize("family", FONTS)
def test_words_about_a_shuffle_are_read(family):
    for text in SHUFFLE_TEXTS:
        for style in ({}, {"fill": DARK, "ink": WHITE}, {"fill": None, "ink": (250, 220, 90)}):
            assert certainty(sign(text, family, **style)) >= 0.9, (text, style)


@pytest.mark.parametrize("family", FONTS)
def test_other_words_are_not_taken_for_a_shuffle(family):
    for text in OTHERS:
        for style in ({}, {"fill": DARK, "ink": WHITE}, {"fill": None, "ink": (250, 220, 90)}):
            assert certainty(sign(text, family, **style)) < 0.5, (text, style)


@pytest.mark.parametrize("size", [13, 20, 48])
def test_small_and_large_letters(size):
    assert certainty(sign("Shuffling the shoe", size=size)) >= 0.9
    assert certainty(sign("Dealer wins", size=size)) < 0.5


def test_new_and_shoe_count_only_together():
    assert certainty(sign("NEW SHOE")) >= 0.9 and certainty(sign("New deck")) >= 0.9
    for text in ("New", "Shoe 3", "New game", "Deck", "Shoe"):
        assert certainty(sign(text)) < 0.5, text


def test_the_words_of_a_line_are_found():
    found = {(w.box.x // 40, w.box.w // 40) for w in find_words(sign("Cards are being shuffled"))}
    assert len(found) >= 4
    looks = [look for w in find_words(sign("Shoe")) for look in w.pictures]
    assert looks and all(look.shape == SIZE and look.dtype == np.uint8 for look in looks)
    assert find_words(np.zeros((4, 4, 3), np.uint8)) == []


class Reader:
    """Takes every word for "shuffling", with the same chance or with one that depends on its picture."""

    labels = LABELS

    def __init__(self, chance=0.0) -> None:
        self.chance = chance

    def predict_proba(self, pictures: np.ndarray) -> np.ndarray:
        chances = np.zeros((len(pictures), len(LABELS)))
        for look, row in zip(pictures, chances, strict=True):
            if look.mean() < 200:  # a plain box is no word
                row[LABELS.index("shuffling")] = self.chance(look) if callable(self.chance) else self.chance
        chances[:, LABELS.index("other")] = 1 - chances.sum(axis=1)
        return chances


def certainty_with(chance, ways=max) -> float:
    """How surely a word that can be seen in several ways is "shuffling", if its pictures have these chances. With
    ``min`` it is one that only a single way shows."""
    picture = sign("Dealer wins")
    word = ways(find_words(picture), key=lambda w: len(w.pictures))
    assert len(word.pictures) >= 4 if ways is max else len(word.pictures) == 1
    return next(p.confidence for p in shuffle_phrases(picture, Reader(chance)) if p.box == word.box)


def test_a_word_is_judged_by_all_its_pictures():
    word = max(find_words(sign("Dealer wins")), key=lambda w: len(w.pictures))

    def except_the_first(first: float, others: float):
        return lambda look: first if (look == word.pictures[0]).all() else others

    assert certainty_with(except_the_first(0.999, 0.02)) < 0.5
    assert certainty_with(except_the_first(0.001, 0.98)) > 0.5
    assert certainty_with(except_the_first(0.6, 0.6)) == pytest.approx(0.6)


def test_a_word_must_also_be_read_in_other_frames():
    word = max(find_words(sign("Dealer wins")), key=lambda w: len(w.pictures))
    known = {look.tobytes() for look in word.pictures}
    assert certainty_with(lambda look: 0.99 if look.tobytes() in known else 0.1) == pytest.approx(0.1)
    assert certainty_with(lambda look: 0.99) == pytest.approx(0.99)


def test_what_only_one_way_shows_must_speak_more_clearly():
    """It may be a piece of a word, or two run together, that looks like another one by accident."""
    assert certainty_with(lambda look: 0.97) == pytest.approx(0.97)
    assert 0.5 < certainty_with(lambda look: 0.97, min) < 0.9
    assert certainty_with(lambda look: 0.8, min) < 0.5
    assert certainty_with(lambda look: 0.9999, min) > 0.99


@pytest.mark.parametrize("seed, t", [(1003030, 85.8), (1003023, 191.9)])
def test_a_banner_over_the_print_on_the_cloth(seed, t):
    scene = mock_scene(seed, seats=seed % 4, rules=Rules(penetration=0.1), penetration_jitter=0, rounds=14)
    line = scene.timeline
    watcher, events = TableWatcher(calibration_of(scene), VisionConfig()), []
    for n in range(round(15 * (t - 2)), round(15 * (t + 0.5))):
        line.advance(n / 15)
        events += shuffles(watcher.process(scene.frame(n / 15), n / 15))
    assert [note.kind for note in line.notes if note.start <= t < note.end] == ["shuffle"]
    assert [e.needs_confirmation for e in events] == [False]


def test_a_banner_half_on_a_card_is_no_shuffle():
    """ "You win 25" lay across a card of mine. The "win" and what was left of the "25" once looked like "shuffle"."""
    shoe = shoes_to_play(12, 5_500_000, 2)[11]
    scene = mock_scene(shoe.seed, seats=shoe.seats, rules=Rules(penetration=shoe.penetration), rounds=shoe.rounds,
                       held_out=shoe.held_out, shoes=1, animated=shoe.animated, times=shoe.times)  # fmt: skip
    line, t = scene.timeline, 195.6
    watcher, events = TableWatcher(calibration_of(scene), VisionConfig()), []
    for n in range(round(15 * (t - 2)), round(15 * (t + 1))):
        line.advance(n / 15)
        events += shuffles(watcher.process(scene.frame(n / 15), n / 15))
    assert "You win 25" in [note.text for note in line.notes if note.start <= t < note.end]
    assert events == []


# -- When an announcement counts. --


class Show:
    """A table that is played on, 15 pictures per second."""

    def __init__(self, seed: int = 1) -> None:
        self.watcher = TableWatcher(
            Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 0.6, 1)), VisionConfig()
        )
        self.t = 0.0
        self.rng = random.Random(seed)
        self.show(Felt())

    def show(self, table: Felt, seconds: float = 0.4) -> list:
        picture, events = table.picture(), []
        for _ in range(round(15 * seconds)):
            self.t += 1 / 15
            events += self.watcher.process(picture, self.t)
        return events

    def deal(self, extra=lambda table: table) -> tuple[Felt, list]:
        """Four cards, one after the other."""
        table, events = Felt(), []
        for x, y in ((300, 380), (400, 60), (334, 380), (368, 380)):
            table.card(self.rng.choice(FACE_LABELS) + self.rng.choice("shdc"), x, y)
            events += self.show(extra(table))
        return table, events

    def rounds(self, count: int = 1, extra=lambda table: table) -> list:
        events = []
        for _ in range(count):
            events += self.deal(extra)[1]
            events += self.show(extra(Felt()), 1)
        return events


def banner(text: str = "Shuffling...", table: Felt | None = None, x: int = 300, y: int = 270) -> Felt:
    return (table or Felt()).panel(text, x, y, 300, 60, size=30, fill=DARK, ink=WHITE)


def shuffles(events) -> list[ShuffleSeen]:
    return [e for e in events if isinstance(e, ShuffleSeen)]


@pytest.fixture(autouse=True)
def nothing_taught():
    yield
    for path in paths.shuffle_cues_dir().iterdir():
        path.unlink()


def test_one_banner_is_one_shuffle():
    show = Show()
    show.rounds(1)
    (event,) = shuffles(show.show(banner(), 2.5) + show.show(Felt(), 1) + show.rounds(1))
    assert not event.needs_confirmation and event.confidence >= 0.9
    assert event.reason == "The table says “shuffling”."


def test_a_banner_that_moves_and_blinks_is_one_shuffle():
    show = Show()
    show.rounds(1)
    events = []
    for n in range(12):
        events += show.show(banner(x=60 + 40 * n), 0.13)
    for _ in range(3):
        events += show.show(banner(x=500), 0.5) + show.show(Felt(), 0.3)
    assert len(shuffles(events + show.rounds(1))) == 1


def test_other_banners_are_no_shuffles():
    show = Show()
    show.rounds(1)
    for text in ("Place your bets", "Good luck!", "Dealer wins", "New round", "Insurance?"):
        assert show.show(banner(text), 0.6) + show.show(Felt()) == []


def test_during_a_round_the_shuffle_waits_for_its_end():
    show = Show()
    table, _ = show.deal()
    show.show(table, 3)
    assert show.show(banner(table=table), 1.5) == []
    kinds = [type(e) for e in show.show(Felt(), 1)]
    assert kinds == [NewRound, ShuffleSeen]


def test_a_window_with_that_word_that_hides_the_cards_is_only_asked_about():
    """It may be a music player. The simulator shuffles between two rounds."""
    show = Show()
    table, _ = show.deal()
    show.show(table, 3)
    covered = Felt().panel("", 200, 20, 400, 520, fill=WHITE).panel("Shuffle", 320, 270, 160, 50, size=30)
    assert show.show(covered, 3) == [], "the round is not over"
    assert show.show(table, 1) == [], "and no card counts again"
    events = show.show(Felt(), 2)
    assert [type(e) for e in events] == [NewRound, ShuffleSeen]
    assert events[1].needs_confirmation and "in the middle of a hand" in events[1].reason


def test_a_button_that_is_always_there_says_nothing():
    def with_button(table: Felt) -> Felt:
        return table.panel("Shuffle", 700, 540, 120, 40)

    show = Show()
    show.watcher.reset()
    show.show(with_button(Felt()))
    assert shuffles(show.rounds(3, with_button)) == []
    (event,) = shuffles(show.show(banner(table=with_button(Felt())), 2))  # but a banner still does
    assert not event.needs_confirmation


def test_a_button_that_comes_after_every_round_is_soon_ignored():
    show, events = Show(), []
    show.rounds(1)
    for _ in range(7):
        events.append(shuffles(show.show(Felt().panel("Shuffle", 700, 540, 120, 40), 1)))
        show.rounds(1)
    assert len(events[0]) == 1 and events[-3:] == [[], [], []]
    assert all(e.needs_confirmation for some in events[1:] for e in some)


def test_a_second_shuffle_after_one_round_is_asked_about():
    show = Show()
    show.rounds(1)
    assert not shuffles(show.show(banner(), 2))[0].needs_confirmation
    show.show(Felt(), 1)
    show.rounds(1)
    (event,) = shuffles(show.show(banner(), 2))
    assert event.needs_confirmation and "hardly a round ago" in event.reason


def test_what_is_hard_to_read_is_asked_about_and_casts_no_doubt_on_what_is_clear(monkeypatch):
    reader = Reader()
    monkeypatch.setattr(words, "built_in", lambda: reader)
    show = Show()
    show.rounds(1)
    reader.chance = 0.6
    (event,) = shuffles(show.show(banner("Shufleboard"), 1))
    assert (
        event.needs_confirmation and "hard to read" in event.reason and event.confidence == pytest.approx(0.6)
    )
    reader.chance = 0.0
    show.show(Felt(), 1)
    show.rounds(1)
    reader.chance = 0.97
    (event,) = shuffles(show.show(banner(), 1))
    assert not event.needs_confirmation


def test_what_is_hard_to_read_is_not_asked_about_for_ever(monkeypatch):
    reader = Reader()
    monkeypatch.setattr(words, "built_in", lambda: reader)
    show, asked = Show(), []
    for _ in range(6):
        show.rounds(2)
        reader.chance = 0.6
        asked.append(len(shuffles(show.show(banner("Shufleboard"), 1))))
        reader.chance = 0.0
        show.show(Felt(), 1)
    assert asked == [1, 1, 1, 0, 0, 0]
    show.rounds(2)
    reader.chance = 0.6
    assert len(shuffles(show.show(banner("Shufleboard", x=20, y=500), 1))) == 1  # this is something else


def test_what_is_hard_to_read_is_learned_when_the_user_confirms_it(monkeypatch):
    reader, asked = Reader(), []
    monkeypatch.setattr(words, "built_in", lambda: reader)
    show = Show()
    show.rounds(12)
    for _ in range(3):
        reader.chance = 0.8
        (event,) = shuffles(show.show(banner("Mischen"), 1))
        asked.append(event.needs_confirmation)
        show.watcher.teach_shuffle(show.t)
        reader.chance = 0.0
        show.show(Felt(), 1)
        assert shuffles(show.rounds(3)) == []
    assert asked == [True, True, False]


def test_what_is_left_of_the_print_on_the_cloth_is_nothing_new(monkeypatch):
    def cloth() -> Felt:
        return Felt().panel(
            "DEALER MUST STAND ON ALL 17s", 150, 280, 600, 40, size=26, fill=None, ink=(230, 200, 120)
        )

    reader = Reader()
    monkeypatch.setattr(words, "built_in", lambda: reader)
    show = Show()
    show.watcher.reset()
    for y in range(226, 246, 2):  # something without any words covers the upper part of the line
        reader.chance = 0.0
        show.show(cloth(), 0.4)
        reader.chance = 0.97  # it takes everything for a shuffle
        assert show.show(cloth().panel("", 100, y, 700, 62, fill=DARK), 0.4) == [], y
        assert show.show(cloth(), 0.4) == [], y  # and then the whole line is there again
    for panel in ({"fill": DARK, "ink": WHITE}, {"fill": None, "ink": WHITE}):
        reader.chance = 0.0
        show.show(cloth(), 0.4)
        show.rounds(2, lambda table: table)
        show.show(cloth(), 0.4)
        reader.chance = 0.97
        assert len(shuffles(show.show(cloth().panel("Text", 300, 180, 300, 62, **panel), 0.6))) == 1


def test_a_shuffle_that_was_going_on_when_the_watching_began_is_asked_about():
    show = Show()
    show.watcher.reset()
    assert show.show(banner(), 1) == []
    (event,) = shuffles(show.show(Felt(), 1))
    assert event.needs_confirmation and "already there" in event.reason


# -- What the user has taught. --


def picture_of_a_shuffle(table: Felt | None = None) -> Felt:
    """An announcement that the word reader does not understand."""
    return (table or Felt()).panel(
        "Karten werden gemischt", 250, 260, 400, 70, size=28, fill=(140, 20, 30), ink=WHITE
    )


def test_a_taught_look_is_asked_about_once_and_then_known_for_good():
    show = Show()
    show.rounds(12)
    assert show.show(picture_of_a_shuffle(), 2) == []
    show.watcher.teach_shuffle(show.t)
    assert len(list(paths.shuffle_cues_dir().iterdir())) == 1
    show.show(Felt(), 1)
    assert shuffles(show.rounds(3)) == []

    (event,) = shuffles(show.show(picture_of_a_shuffle(), 2))
    assert event.needs_confirmation and "only once" in event.reason
    show.watcher.teach_shuffle(show.t)  # "yes, that was one"
    show.show(Felt(), 1)
    assert shuffles(show.rounds(3)) == []
    (event,) = shuffles(show.show(picture_of_a_shuffle(), 2))
    assert not event.needs_confirmation

    later = Show(seed=2)  # the app was started again
    assert shuffles(later.rounds(3)) == []
    (event,) = shuffles(later.show(picture_of_a_shuffle(), 2))
    assert not event.needs_confirmation


def test_a_late_answer_confirms_what_was_asked_about():
    show = Show()
    show.rounds(12)
    show.show(picture_of_a_shuffle(), 2)
    show.watcher.teach_shuffle(show.t)
    show.rounds(3)
    assert shuffles(show.show(picture_of_a_shuffle(), 2))
    show.show(Felt(), 14)
    show.watcher.teach_shuffle(show.t)
    assert [c.proven for c in TaughtShuffles().cuttings] == [True]


def test_a_taught_look_that_is_never_confirmed_is_forgotten():
    show = Show()
    show.rounds(12)
    show.show(picture_of_a_shuffle(), 2)
    show.watcher.teach_shuffle(show.t)
    asked = 0
    for _ in range(5):
        show.show(Felt(), 1)
        show.rounds(2)
        asked += len(shuffles(show.show(picture_of_a_shuffle(), 1)))
    assert asked == 3
    assert TaughtShuffles().cuttings == []


def test_a_lesson_at_the_very_beginning_is_kept_until_it_can_be_understood():
    show = Show()
    show.show(picture_of_a_shuffle(), 1)
    show.watcher.teach_shuffle(show.t)
    assert not list(paths.shuffle_cues_dir().iterdir())
    show.show(Felt(), 1)
    show.rounds(10)
    assert len(list(paths.shuffle_cues_dir().iterdir())) == 1
    assert len(shuffles(show.show(picture_of_a_shuffle(), 1))) == 1


def test_nothing_is_learned_if_nothing_was_unusual():
    show = Show()
    show.rounds(12)
    show.watcher.teach_shuffle(show.t)
    assert not list(paths.shuffle_cues_dir().iterdir())


def test_what_the_reader_understands_need_not_be_learned():
    show = Show()
    show.rounds(12)
    assert len(shuffles(show.show(banner(), 1))) == 1
    show.watcher.teach_shuffle(show.t)
    assert not list(paths.shuffle_cues_dir().iterdir())
    assert shuffles(show.show(Felt(), 1) + show.rounds(1)) == []  # it was the same shuffle


def test_a_damaged_file_is_ignored(caplog):
    (paths.shuffle_cues_dir() / "shuffle-0001.npz").write_bytes(b"nothing of use")
    assert TaughtShuffles().cuttings == []
    assert "Ignoring" in caplog.text


def test_a_damaged_file_does_not_stay_open(caplog):
    """On Windows nobody could delete it then."""
    path = paths.shuffle_cues_dir() / "shuffle-0001.npz"
    path.write_bytes(b"PK\x03\x04 cut off")
    assert TaughtShuffles().cuttings == []
    assert "Ignoring" in caplog.text and left_open(path) == []


def test_cards_are_counted_afresh_after_the_user_says_that_the_shoe_was_shuffled():
    show = Show()
    show.rounds(1)
    show.watcher.teach_shuffle(show.t)
    assert sum(isinstance(e, CardSeen) for e in show.rounds(1)) == 4


@pytest.mark.parametrize("seed", range(6))
def test_only_the_part_that_has_changed_is_compared(seed):
    rng = np.random.default_rng(seed)
    last = rng.integers(0, 256, (16 * 8, 30 * 8, 3), np.uint8)
    for _ in range(40):
        now = last.copy()
        y, x = rng.integers(0, len(last), rng.integers(0, 4)), rng.integers(0, last.shape[1], 4)
        for row, column in zip(y, x, strict=False):
            now[row, column, rng.integers(0, 3)] ^= 255
        squares, pixels = _where_different(now, last)
        changed = (now != last).any(axis=2)
        assert changed[pixels].sum() == changed.sum()  # nothing outside of it
        part = changed[pixels]
        if not changed.any():
            assert part.size == 0
            continue
        assert np.zeros((16, 30))[squares].size * 64 == part.size
        assert (
            part[:8].any() and part[-8:].any() and part[:, :8].any() and part[:, -8:].any()
        )  # no more than needed

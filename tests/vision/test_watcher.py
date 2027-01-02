"""The whole chain from pictures to events, on hand-laid tables and on whatever else a screen may show."""

import time
from collections.abc import Sequence

import numpy as np
import pytest
from PySide6.QtCore import Qt

from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    FACE_LABELS,
    Calibration,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    HandTotal,
    NewRound,
    Rect,
    Zone,
)
from blackjack_coach.vision import TableWatcher, load_rank_model
from blackjack_coach.vision import memory as memory_module
from blackjack_coach.vision import shuffles as shuffles_module
from blackjack_coach.vision import watcher as watcher_module
from blackjack_coach.vision.printed import Totals
from blackjack_coach.vision.ranks import LABELS

from .felt import BLACK, WHITE, Felt
from .test_sheets import moments_of

TABLE = Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 0.6, 1))


class Show:
    """Shows pictures to a watcher, 15 per second."""

    def __init__(self, **options) -> None:
        self.watcher = TableWatcher(TABLE, VisionConfig(), **options)
        self.t = 50.0
        self.every = 1 / 15  # seconds from one picture to the next

    def show(self, what: Felt | np.ndarray, seconds: float = 0.4, covered: tuple[Rect, ...] = ()) -> list:
        """``covered`` are the places of the app's own windows."""
        picture = what.picture() if isinstance(what, Felt) else what
        events = []
        for _ in range(round(seconds / self.every)):
            self.t += self.every
            events += self.watcher.process(picture, self.t, covered)
        return events


def told(events: Sequence) -> list[str]:
    """Events in short, such as "K player" for a card."""
    return [f"{e.label} {e.zone}" if isinstance(e, CardSeen) else type(e).__name__ for e in events]


def count(events: Sequence) -> list[str]:
    """The ranks that are counted after these events."""
    cards = {}
    for event in events:
        match event:
            case CardSeen(card_id=i, label=label) | CardRelabelled(card_id=i, label=label):
                cards[i] = label
            case CardRetracted(card_id=i):
                del cards[i]
    return sorted(cards.values())


def first_deal() -> Felt:
    return Felt().card("Kh", 300, 380).card("9s", 400, 60).card("6d", 334, 380)


# -- A round. --


def test_a_round_and_the_beginning_of_the_next():
    show = Show()
    assert show.show(Felt(), 1) == []
    assert told(show.show(Felt().card("Kh", 300, 380))) == ["K player"]
    assert told(show.show(Felt().card("Kh", 300, 380).card("9s", 400, 60))) == ["9 dealer"]
    more = show.show(first_deal())
    assert told(more) == ["6 player"]
    assert told(show.show(first_deal().card("5c", 368, 380), 2)) == ["5 player"]
    assert told(show.show(Felt(), 1)) == ["NewRound"]
    assert told(show.show(Felt().card("Kh", 300, 380))) == ["K player"]  # another one at the same place


def test_what_is_told_about_a_card():
    show = Show()
    show.show(Felt())
    start = show.t
    (card,) = show.show(Felt().card("Qh", 300, 380, 150))
    assert start < card.t <= start + 0.1  # when it first lay there, not when it was certain
    assert (card.label, card.zone, card.joins, card.needs_confirmation) == ("Q", Zone.PLAYER, None, False)
    assert card.confidence > 0.9 and card.candidates[0][0] == "Q"
    assert card.picture.ndim == 3 and card.picture.shape[2] == 3
    # The patch is what the recogniser was given, so that a correction can be learned from it.
    chance = load_rank_model().predict_proba(card.patch[None])[0]
    assert chance.max() == pytest.approx(card.confidence, abs=0.02)
    assert LABELS[int(chance.argmax())] == "Q"


def test_a_pointer_that_crosses_the_ranks_changes_nothing():
    show = Show()
    show.show(Felt())
    assert len(show.show(first_deal())) == 3
    for x in range(290, 440, 6):
        assert show.show(first_deal().pointer(x, 385 + x % 7), 0.07) == []
    assert show.show(first_deal(), 1) == []


def test_the_next_deal_has_the_same_ranks_at_the_same_places():
    """On a table without animation. The suits show that these are other cards, before anything else happens."""
    show = Show()
    show.show(Felt())
    show.show(first_deal().card("8c", 434, 60), 1)
    again = Felt().card("Ks", 300, 380).card("9h", 400, 60).card("6c", 334, 380)
    assert told(show.show(again)) == ["NewRound", "K player", "9 dealer", "6 player"]
    assert show.show(again, 2) == []


@pytest.mark.parametrize("veil", [None, (0, 0, 0)])
def test_a_banner_over_the_dealers_second_card_is_no_new_deal(veil):
    show = Show()
    show.show(Felt())
    dim = 0.0 if veil is None else 0.5
    show.show(first_deal().card("8c", 434, 60), 1)
    over = Felt().card("Kh", 300, 380, dim=dim).card("9s", 400, 60, dim=dim).card("6d", 334, 380, dim=dim)
    over = over.card("8c", 434, 60, dim=dim).panel("Dealer wins", 432, 40, 300, 60, size=30)
    assert show.show(over, 3) == []
    assert show.show(first_deal().card("8c", 434, 60), 1) == []


def test_our_own_window_hides_cards_even_where_the_table_is_not_known():
    """The watching began with the cards on the table, so nobody knows what lies under them. Then one of the app's
    windows covered them while another player got a card. The round was taken to be over, and the card retracted."""
    show = Show()
    assert count(show.show(first_deal(), 1)) == ["6", "9", "K"]
    window = Rect(270, 30, 200, 450)
    hidden = first_deal().panel(
        "Best action", window.x, window.y, window.w, window.h, fill=(30, 30, 34), ink=WHITE
    )
    assert told(show.show(hidden.card("4c", 700, 380), 3, (window,))) == ["4 other"]
    assert show.show(first_deal().card("4c", 700, 380), 1) == []


def test_a_window_that_covers_the_table_for_a_while_does_not_change_the_count():
    show = Show()
    page = Felt(900, 600, WHITE).panel(
        "Today: 7 of 10 people like tea", 100, 200, 500, 60, size=30, fill=None
    )
    events = show.show(Felt()) + show.show(first_deal())
    assert show.show(page, 0.3) + show.show(first_deal()) == []
    events += show.show(page, 3) + show.show(first_deal(), 1)
    assert count(events) == ["6", "9", "K"]
    assert told(show.show(first_deal().card("2c", 368, 380))) == ["2 player"]


def seen_as_the_app_does(show: Show, picture: np.ndarray, seconds: float = 0.4) -> list:
    """Each picture is first compared with what the table looks like, and looked for around its place if it differs."""
    events = []
    wide = np.zeros((1800, 2700, 3), np.uint8)
    wide[600:1200, 900:1800] = picture
    for _ in range(round(15 * seconds)):
        if show.watcher.table.in_place(picture) or show.watcher.table.find(wide, (900, 600)) == (900, 600):
            events += show.show(picture, 1 / 15)
        else:
            show.t += 1 / 15
    return events


def printed(*cards: tuple[str, int, int]) -> np.ndarray:
    felt = Felt().panel("BLACKJACK PAYS 3 TO 2", 500, 250, 380, 40, size=26, fill=None)
    felt = felt.panel("Dealer must stand on all 17s", 500, 290, 380, 30, size=18, fill=None)
    for card in cards:
        felt.card(*card)
    return felt.picture()


@pytest.mark.parametrize("light", [0.36, 0.55, 0.75])
@pytest.mark.parametrize(
    "table", [printed, lambda *cards: Felt().picture() if not cards else first_deal().picture()]
)
def test_the_cards_of_a_darkened_table_are_still_there(light, table):
    """Some simulators darken the table for a message, and the cards cannot be read then. They were taken to be gone,
    the round to be over, and counted again when the light came back."""
    show = Show()
    deal = table(("Kh", 300, 380), ("9s", 400, 60), ("6d", 334, 380))
    seen_as_the_app_does(show, table(), 1)
    assert count(seen_as_the_app_does(show, deal, 1.5)) == ["6", "9", "K"]
    assert seen_as_the_app_does(show, (deal * light).astype(np.uint8), 4) == []
    assert seen_as_the_app_does(show, deal, 1.5) == []
    assert told(seen_as_the_app_does(show, table(), 1.5)) == ["NewRound"], "the light is back"


def test_a_round_that_ends_while_the_table_is_dark_is_over_when_the_light_is_back():
    show = Show()
    deal = printed(("Kh", 300, 380), ("9s", 400, 60), ("6d", 334, 380))
    seen_as_the_app_does(show, printed(), 1)
    assert count(seen_as_the_app_does(show, deal, 1.5)) == ["6", "9", "K"]
    assert seen_as_the_app_does(show, (deal * 0.4).astype(np.uint8), 3) == []
    assert told(seen_as_the_app_does(show, printed(), 2)) == ["NewRound"]
    assert told(seen_as_the_app_does(show, printed(("2c", 300, 380)), 1)) == ["2 player"]


@pytest.mark.parametrize("style", [{}, {"court": "letter"}, {"court": "letter", "font": "DejaVu Sans"}])
def test_an_equal_card_on_one_whose_rank_is_covered_is_new(style):
    for second in range(320, 385, 5):  # its rank may lie where the first one has its letter in the middle
        show = Show()
        show.show(Felt(**style))
        show.show(Felt(**style).card("Kh", 300, 380))
        both = Felt(**style).card("Kh", 300, 380).card("Kh", second, 410 if second < 335 else 380)
        assert told(show.show(both.panel("", 280, 370, 36, 32, fill=(30, 30, 50)))) == ["K player"], second


@pytest.mark.parametrize("style", [{}, {"rank_height": 0.3}])
def test_a_card_that_slides_away_from_under_a_new_one_is_the_old_one(style):
    """The new card is at its place at once. It stays there, but that is no trace of the old one."""
    for new in range(330, 390, 8):
        show = Show()
        show.show(Felt(**style))
        events = show.show(Felt(**style).card("5h", 300, 380))
        for old, seconds in ((298, 0.14), (290, 0.07), (300 - (new - 300) // 2, 0.8)):
            events += show.show(Felt(**style).card("5h", old, 380).card("2c", new, 380), seconds)
        assert told(events) == ["5 player", "2 player"], new


SMALL_INDEX = {"suit_place": "none", "shadow": 0.0, "rank_height": 0.12, "margin": (0.09, 0.07)}


@pytest.mark.parametrize("style", [{}, SMALL_INDEX, {**SMALL_INDEX, "inner_frame": True}])
def test_an_upcard_that_makes_room_for_the_hole_card_is_the_old_one(style):
    """Its upper edge looks the same at both places, but that is no trace of it at the first one."""
    for aside in range(8, 68, 6):
        show = Show()
        show.show(Felt(**style))
        assert told(show.show(Felt(**style).card("7s", 400, 60, 100))) == ["7 dealer"]
        assert show.show(Felt(**style).card("7s", 400 - aside, 60, 100)) == [], aside
        assert show.show(Felt(**style).card("7s", 400 - aside, 60, 100).back(412, 60, 100)) == [], aside


def ranks_in_a_row(**style) -> Felt:
    """All thirteen ranks side by side, black and red in turns."""
    row = Felt(1100, 600, **style)
    for n, rank in enumerate(FACE_LABELS):
        row.card(rank + "sh"[n % 2], 12 + 83 * n, 330, 115)
    return row


@pytest.mark.parametrize(
    "style",
    [
        {},
        {"italic": True},
        {"font": "DejaVu Sans", "court": "letter"},
        {"suit_place": "none", "court": "crown"},
    ],
)
def test_a_banner_over_a_part_of_the_cards_makes_no_new_ones(style):
    show = Show()
    show.show(Felt(1100, 600))
    assert count(show.show(ranks_in_a_row(**style))) == sorted(FACE_LABELS)
    ranks = [c.box for c in show.watcher.last_observation.cards]
    top, high = min(r.y for r in ranks), max(r.h for r in ranks)
    # The lower half of an 8 could be a Q, and that of a 9 a 3. Court cards have a second letter in the middle.
    for part in (0.25, 0.4, 0.55, 0.7, 1.3, 2.0, 2.7):
        edge = top + round(part * high)
        for y in (edge - 120, edge):  # it comes from above, then from below
            banner = ranks_in_a_row(**style).panel("", -10, y, 1120, 120, fill=(30, 30, 50))
            assert show.show(banner, 0.8) == [], (part, y < edge)
            assert show.show(ranks_in_a_row(**style), 0.3) == []


@pytest.mark.parametrize(
    ("court", "high", "first", "aside", "edge"),
    [
        ("picture", 67, "Kd", 24, 27),
        ("picture", 64, "6s", 20, 34),
        ("picture", 70, "Kd", 22, 30),
        ("crown", 70, "Jc", 26, 28),
        ("crown", 70, "Kd", 28, 28),
    ],
)
def test_what_a_banner_leaves_of_a_card_below_another_one_is_no_new_one(court, high, first, aside, edge):
    """Together with the edge of the banner, the strip that still shows looks like a seven."""
    style = {"court": court, "rank_height": 0.13, "suit_place": "below", "margin": (0.026, 0.027)}
    style |= {"font": "P052", "face": "big suit"}

    def hand() -> Felt:
        return Felt(**style).card(first, 300, 380, high).card("Js", 300 + aside, 380, high)

    show = Show()
    show.show(Felt(**style))
    assert count(show.show(hand())) == sorted([first[0], "J"])
    assert show.show(hand().panel("", 200, 290 + edge, 300, 90, fill=(120, 16, 32)), 1) == []
    assert show.show(hand(), 1) == []


# -- Pictures of any kind. --


def test_an_unchanged_picture_costs_almost_nothing():
    show = Show()
    pictures = [first_deal().picture(), first_deal().card("5c", 368, 380).picture()]

    def seconds(picture) -> float:
        start = time.thread_time()  # whatever else this computer does
        show.show(picture, 1 / 15)
        return time.thread_time() - start

    changed = np.median([seconds(pictures[n % 2]) for n in range(12)])
    same = np.median([seconds(pictures[1]) for _ in range(30)])
    assert same < changed / 8


def test_it_looks_for_a_part_of_a_card_only_once_in_a_picture(monkeypatch):
    """When a round ends at a full table, the tracker asks up to 65 times in one picture whether a part of a card can still
    be seen. On a slow computer that made the app miss the next cards."""
    corners, looks = [], []
    details, look = watcher_module._details, TableWatcher._is_a_part_there
    monkeypatch.setattr(watcher_module, "_details", lambda corner: corners.append(corner) or details(corner))
    monkeypatch.setattr(
        TableWatcher, "_is_a_part_there", lambda self, card: looks.append((t, id(card))) or look(self, card)
    )
    watcher = None
    for zones, t, frame in moments_of(4_000_200, 3, True, 1512, step=1 / 15):
        watcher = watcher or TableWatcher(zones, VisionConfig())
        watcher.process(frame, t)
        if t > 13:
            break
    assert len(looks) == len(set(looks)) > 50
    assert len(corners) == len({corner.ctypes.data for corner in corners}) < 30


@pytest.fixture
def what_can_wait(monkeypatch) -> list[str]:
    """What is done besides reading cards, each time it is."""
    done = []

    def note(owner, name: str, what: str) -> None:
        do = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *given: done.append(what) or do(*given))

    note(shuffles_module, "shuffle_phrases", "words")
    note(Totals, "_look_at", "totals")
    note(memory_module, "_compare", "table")
    return done


def test_on_a_slow_computer_the_cards_come_first(what_can_wait):
    """Only the newest picture is read then. Each one in which a card moves or is new counts, and the words, the totals
    and the looks of the table around the cards take as long to read as the cards."""
    show, table = Show(), first_deal()
    show.show(Felt(), 1)
    show.show(table, 2)
    assert {*what_can_wait} == {"words", "totals", "table"}
    what_can_wait.clear()
    show.every = 0.3
    cards, events = [], []
    for n, card in enumerate(("2s", "3d", "4c", "2h", "5s")):  # another player gets one card after the other
        cards.append((card, 620 + 22 * n, 400))
        more = first_deal()
        for each in cards:
            more.card(*each)
        events += show.show(more, 0.3)
        assert what_can_wait == [], n
    assert told(events + show.show(more, 1.2)) == [f"{rank} other" for rank in "23425"]
    assert {*what_can_wait} == {"words", "totals", "table"}


def test_but_not_for_ever(what_can_wait):
    """Something may go on moving, such as a badge that is taken for a card."""
    show = Show()
    show.show(Felt(), 1)
    show.show(first_deal(), 2)
    what_can_wait.clear()
    show.every = 0.3
    for n in range(10):
        show.show(first_deal().card("2s", 560 + 30 * (n % 2), 420), 0.3)
    assert {*what_can_wait} == {"words", "totals", "table"}


def test_the_caller_may_use_the_same_memory_for_every_picture():
    show = Show()
    memory = Felt().picture()
    show.show(memory)
    memory[:] = first_deal().picture()
    assert len(show.show(memory)) == 3
    memory[:] = Felt().picture()
    assert told(show.show(memory, 1)) == ["NewRound"]


STRANGE = {
    "nothing": None,
    "empty": np.empty((0, 0, 3), np.uint8),
    "one pixel": np.zeros((1, 1, 3), np.uint8),
    "a line": np.zeros((3, 900, 3), np.uint8),
    "small": np.full((50, 50, 3), 255, np.uint8),
    "black": np.zeros((600, 900, 3), np.uint8),
    "white": np.full((600, 900, 3), 255, np.uint8),
    "grey": np.tile(np.arange(256, dtype=np.uint8), (300, 4)),
    "fractions": np.random.default_rng(0).random((600, 900, 3)),
    "noise": np.random.default_rng(0).integers(0, 256, (600, 900, 3), np.uint8),
    "stripes": np.kron(np.arange(75)[:, None] % 2 * 255, np.ones((8, 900), int))[:, :, None].repeat(3, 2),
    "text": "a picture",
}
STRANGE["stripes"] = STRANGE["stripes"].astype(np.uint8)


@pytest.mark.parametrize("name", STRANGE)
def test_strange_pictures_do_no_harm(name):
    show = Show()
    events = show.show(Felt()) + show.show(first_deal())
    strange = show.show(STRANGE[name], 0.2)
    assert strange == []
    events += show.show(first_deal(), 1)
    assert count(events) == ["6", "9", "K"]


def test_other_forms_of_the_same_picture():
    picture = first_deal().picture()
    with_alpha = np.dstack([picture, np.full(picture.shape[:2], 255, np.uint8)])
    backwards = picture[::-1, ::-1][::-1, ::-1]  # the same picture, with its pixels in no simple order
    for other in (with_alpha, backwards, np.asfortranarray(picture)):
        assert len(Show().show(other)) == 3


def test_the_window_changes_its_size():
    show = Show()
    show.show(Felt())
    show.show(first_deal())
    larger = Felt(1125, 750).card("Kh", 375, 475, 150).card("9s", 500, 75, 150).card("6d", 418, 475, 150)
    assert not [e for e in show.show(larger, 2) if isinstance(e, NewRound)]
    assert {c.label for c in show.watcher.last_observation.cards} == {"K", "9", "6"}


# -- Large windows on high-resolution screens. --


@pytest.mark.parametrize(("times", "card"), [(4, 680), (3, 90)])
def test_a_round_in_a_large_window(times, card):
    """Most games grow with their window. Some do not, and then small cards lie on a large table."""

    def table(*cards: tuple[str, int, int]) -> Felt:
        felt = Felt(900 * times, 600 * times)
        for text, n, y in cards:
            felt.card(text, 300 * times + round(0.3 * card * n), y * times, card)
        return felt

    show, deal = Show(), [("Kh", 0, 380), ("9s", 1, 60), ("6d", 1, 380)]
    assert show.show(table(), 0.4) == []
    events = [told(show.show(table(*deal[: n + 1]))) for n in range(3)]
    assert events == [["K player"], ["9 dealer"], ["6 player"]]
    deal.append(("5c", 2, 380))
    assert told(show.show(table(*deal), 3)) == ["5 player"]
    text = card / 5  # the words are as large as the ranks
    x, y, w, h = 300 * times, 240 * times, round(12 * text), round(2 * text)
    banner = table(*deal).panel("Shuffling...", x, y, w, h, size=round(text), fill=(20, 20, 26), ink=WHITE)
    assert show.show(banner, 1) == []
    assert told(show.show(table(), 0.8)) == ["NewRound", "ShuffleSeen"]
    assert told(show.show(table(("Kh", 0, 380)))) == ["K player"]


def desktop() -> Felt:
    """A desktop with icons, a text window, a table of numbers and a task bar."""
    left = Qt.AlignmentFlag.AlignLeft
    page = Felt(1100, 720, (120, 90, 60))
    for n, name in enumerate(("Trash", "Home", "A. Notes", "7 photos", "Q3 report", "Games")):
        page.panel("", 24, 24 + 84 * n, 44, 40, corner=6)
        page.panel(name, 6, 66 + 84 * n, 90, 20, size=12, fill=None, ink=WHITE)
    page.panel("", 120, 30, 520, 420).panel(
        "Letter - Editor", 120, 30, 520, 26, size=13, fill=(225, 225, 228)
    )
    lines = (
        "Dear Jack,",
        "10 days ago I bought a new car and shoes.",
        "A good deal!",
        "6 or 7 people came.",
    )
    for n, line in enumerate(lines * 3):
        page.panel(line, 126, 62 + 28 * n, 500, 26, size=15, fill=None, align=left, bold=False)
    page.panel("", 660, 60, 420, 560)
    for row in range(22):
        for column in range(6):
            value = FACE_LABELS[(row * 5 + column * 3) % 13]
            page.panel(value, 662 + 69 * column, 62 + 25 * row, 68, 24, size=14, align=left, bold=False)
    page.panel("Start", 0, 690, 80, 30, fill=(40, 40, 48), ink=WHITE, size=14)
    return page.panel("10:27", 1030, 690, 70, 30, fill=(40, 40, 48), ink=WHITE, size=14)


def test_a_desktop_without_a_table():
    show = Show()
    events = show.show(desktop(), 0.5)
    for n in range(3):  # somebody works there
        events += show.show(desktop().panel("Menu\nOpen\nClose\nQuit", 200 + 80 * n, 200, 130, 120), 0.4)
        events += show.show(desktop().pointer(300 + 50 * n, 90), 0.4)
    assert events == []


# -- Another recogniser, another table. --


class Fixed:
    """Reads the same in every patch."""

    labels = LABELS

    def __init__(self, label: str, confidence: float = 0.99) -> None:
        self.label, self.confidence = label, confidence

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        chances = np.full((len(patches), 14), (1 - self.confidence) / 13)
        chances[:, LABELS.index(self.label)] = self.confidence
        return chances


def test_a_retrained_recogniser_is_used_at_once():
    show = Show(model=Fixed("junk"))
    table = Felt().card("Kh", 300, 380)
    assert show.show(Felt()) + show.show(table) == []
    show.watcher.set_model(Fixed("4", 0.92))
    assert told(show.show(table)) == ["4 player"]  # although the picture is the same
    show.watcher.set_model(load_rank_model())
    (better,) = show.show(table, 2)
    assert isinstance(better, CardRelabelled) and better.label == "K"


def test_a_card_that_is_hard_to_read_is_asked_about():
    show = Show(model=Fixed("4", 0.7))
    show.show(Felt())
    (card,) = show.show(Felt().card("4h", 300, 380), 2)
    assert card.needs_confirmation and card.confidence == pytest.approx(0.7)


def test_after_a_reset_everything_is_new():
    show = Show()
    show.show(Felt())
    before = show.show(first_deal())
    show.watcher.reset()
    assert show.watcher.last_observation is None
    after = show.show(first_deal())
    assert sorted(told(before)) == sorted(told(after))
    assert not {e.card_id for e in before} & {e.card_id for e in after}


def test_a_shuffle_that_is_announced_during_a_round_is_told_after_it():
    show = Show()
    show.show(Felt(), 1)
    show.show(first_deal(), 4)
    banner = first_deal().panel("Shuffling...", 300, 260, 300, 60, size=30, fill=(20, 20, 26), ink=WHITE)
    assert show.show(banner, 2) + show.show(first_deal(), 1) == []
    events = show.show(Felt(), 1)
    assert told(events) == ["NewRound", "ShuffleSeen"]
    assert events[1].needs_confirmation is False and "huffling" in events[1].reason
    text, confidence = show.watcher.last_observation.shuffle_cue or ("", 0)
    assert (text, confidence) in [("", 0), (events[1].reason, events[1].confidence)]


def test_cards_that_lie_on_the_table_during_the_shuffle_are_old():
    show = Show()
    show.show(Felt(), 1)
    show.show(first_deal(), 1)
    show.watcher.teach_shuffle(show.t)  # the user says it
    assert show.show(first_deal(), 1) == []
    assert told(show.show(Felt(), 1)) == ["NewRound"]
    assert told(show.show(Felt().card("9h", 300, 380).card("9s", 400, 60))) == ["9 player", "9 dealer"]


# -- What the table says its hands make. --


class TakesThreesForFives:
    """A recogniser that cannot tell a 3 from a 5, and mostly says 5."""

    labels = LABELS

    def __init__(self, sure: float) -> None:
        self.model, self.sure = load_rank_model(), sure

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        chances = self.model.predict_proba(patches).copy()
        three, five = LABELS.index("3"), LABELS.index("5")
        either = chances[:, three] + chances[:, five]
        chances[:, three], chances[:, five] = (1 - self.sure) * either, self.sure * either
        return chances


def with_total(total: str, *cards: str) -> Felt:
    """My hand with what it makes above it, and the dealer's first card."""
    table = Felt().card("9s", 400, 60)
    for n, card in enumerate(cards):
        table.card(card, 300 + 34 * n, 380)
    return table.panel(total, 320, 342, 60, 26, corner=13, fill=BLACK, ink=WHITE)


def on_the_lower_edge(total: str, *cards: str) -> Felt:
    """The same where the total lies on the cards, whose ranks are close to their edges."""
    table = Felt(rank_height=0.125, margin=(0.014, 0.004)).card("9s", 400, 60)
    for n, card in enumerate(cards):
        table.card(card, 300 + 34 * n, 380)
    return table.panel(total, 320, 482, 60, 26, size=20, corner=13, fill=BLACK, ink=WHITE) if total else table


def learns_the_totals(show: Show, with_total=with_total) -> None:
    """Some rounds without a 3 or a 5."""
    rounds = (
        ("17", "Kh", "7c"),
        ("12", "4d", "8h"),
        ("8/18", "As", "7d"),
        ("15", "6h", "9d"),
        ("19", "Qd", "9c"),
    )
    for total, *cards in rounds:
        events = show.show(with_total(total, *cards), 2)
        assert not any(isinstance(e, CardRelabelled) for e in events)
        show.show(Felt(), 1)


@pytest.mark.parametrize("sure", [0.6, 0.95])
def test_the_total_that_the_table_prints_puts_a_misread_card_right(sure):
    show = Show(model=TakesThreesForFives(sure))
    learns_the_totals(show)
    events = show.show(with_total("13", "Kd", "3s"), 2)
    seen = {e.label: e for e in events if isinstance(e, CardSeen)}
    assert sorted(seen) == ["5", "9", "K"] and seen["5"].needs_confirmation is (sure < 0.9)
    ids = tuple(seen[label].card_id for label in ("K", "5"))
    assert events[-2:] == [CardRelabelled(ids[1], "3", total="13"), HandTotal(ids, "13")]


def test_a_rank_that_is_upside_down_is_not_taken_for_the_total():
    """In the lower corner of a 6 there is something like a 9, and near the edge that is where the totals are."""
    show = Show()
    learns_the_totals(show, on_the_lower_edge)
    events = show.show(on_the_lower_edge("12", "4d", "8h"), 2)
    assert [e.total for e in events if isinstance(e, HandTotal)] == ["12"]
    show.show(Felt(), 1)
    events = show.show(on_the_lower_edge("", "As", "6h"), 3)
    assert sorted(told(events)) == ["6 player", "9 dealer", "A player"]
    assert not any(isinstance(e, HandTotal) for e in events)


def test_without_a_known_place_for_totals_nothing_is_said():
    show = Show(model=TakesThreesForFives(0.95))
    events = show.show(with_total("13", "Kd", "3s"), 3)
    assert sorted(told(events)) == ["5 player", "9 dealer", "K player"]


def test_after_a_reset_the_totals_may_be_somewhere_else():
    show = Show(model=TakesThreesForFives(0.95))
    learns_the_totals(show)
    show.watcher.reset()
    assert not any(isinstance(e, HandTotal) for e in show.show(with_total("13", "Kd", "3s"), 3))


def test_a_card_that_a_total_has_brought_in_belongs_to_what_it_is_the_total_of():
    """After a split the total was compared with the other card alone, and a right hand was asked about."""
    show = Show()
    learns_the_totals(show)
    [ten] = [
        e.card_id for e in show.show(with_total("10", "Kd"), 1) if isinstance(e, CardSeen) and e.label == "K"
    ]
    show.show(with_total("13", "Kd", "3s"), 0.1)
    events = show.show(with_total("13", "Kd"), 3)
    [three] = [e.card_id for e in events if isinstance(e, CardSeen)]
    assert {e.cards for e in events if isinstance(e, HandTotal)} == {(ten, three)}


def test_what_the_user_calls_a_card_is_not_doubted_by_the_watcher():
    show = Show(model=TakesThreesForFives(0.95))
    learns_the_totals(show)
    events = show.show(with_total("20", "Kd", "Qs"), 0.4)
    [queen] = [e.card_id for e in events if isinstance(e, CardSeen) and e.label == "Q"]
    show.watcher.settle(queen, "7")
    events = show.show(with_total("20", "Kd", "Qs"), 3)
    assert [type(e) for e in events] == [HandTotal]  # it does not fit, but that is for the user to say

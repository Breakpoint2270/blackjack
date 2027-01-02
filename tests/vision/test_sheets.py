"""The pieces of paper that a picture is taken apart into, so that only what has changed is searched."""

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import recogniser as recogniser_module
from blackjack_coach.vision.familiar import _corners
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.vision.sheets import Finds, Sheet, Sheets
from blackjack_coach.vision.symbols import BLOCK, darkness_image

WHITE, GREEN = (255, 255, 255), (55, 95, 20)


def picture(*cards: Rect, width: int = 803, height: int = 602) -> np.ndarray:
    """White rectangles on a green table that is not quite even."""
    noise = np.random.default_rng(1).integers(0, 6, (height, width, 1), np.uint8)
    table = np.full((height, width, 3), GREEN, np.uint8) + noise
    for card in cards:
        table[card.y : card.bottom, card.x : card.right] = WHITE
    return table


def taken_apart(table: np.ndarray, sheets: Sheets | None = None) -> Sheets:
    sheets = sheets or Sheets()
    sheets.show(table, darkness_image(table))
    return sheets


def owners(sheets: Sheets, shape: tuple[int, int]) -> np.ndarray:
    """To how many pieces each block of the picture belongs, and to which one (counted from 1)."""
    number, owner = (np.zeros([-(-side // BLOCK) for side in shape], int) for _ in range(2))
    for n, sheet in enumerate(sheets.all, start=1):
        (top, left), (rows, columns) = (sheet.place.y // BLOCK, sheet.place.x // BLOCK), sheet.blocks.shape
        part = np.s_[top : top + rows, left : left + columns]
        number[part] += sheet.blocks
        owner[part][sheet.blocks] = n
    return number, owner


def near_by(number: int, seed: int) -> list[Rect]:
    rng = np.random.default_rng(seed)
    return [
        Rect(int(rng.integers(0, 760)), int(rng.integers(0, 560)), *map(int, rng.integers(8, 130, 2)))
        for _ in range(number)
    ]


@pytest.mark.parametrize("seed", range(12))
def test_all_the_paper_is_on_one_piece_with_some_of_the_table_around_it(seed):
    table = picture(*near_by(3 + seed, seed))
    sheets = taken_apart(table)
    number, owner = owners(sheets, table.shape[:2])
    assert number.max() == 1
    assert (number[sheets.paper] == 1).all()
    around = cv2.dilate(sheets.paper.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    np.testing.assert_array_equal(around, number == 1)
    for n in range(1, len(sheets.all) + 1):  # nowhere does a piece touch another one
        beside = cv2.dilate((owner == n).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        assert set(np.unique(owner[beside])) <= {0, n}


@pytest.mark.parametrize("seed", range(12))
def test_a_piece_shows_what_is_there_and_nothing_else(seed):
    table = picture(*near_by(4 + seed, 100 + seed))
    sheets = taken_apart(table)
    for sheet in sheets.all:
        x, y, w, h = sheet.place.x, sheet.place.y, sheet.place.w, sheet.place.h
        mine = sheet.blocks.repeat(BLOCK, axis=0).repeat(BLOCK, axis=1)[:h, :w]
        there = table[y : y + h, x : x + w]
        np.testing.assert_array_equal(sheet.look, np.where(mine[:, :, None], there, 0))
        for row, column in ((0, 0), (h - 1, 0), (0, w - 1), (h - 1, w - 1), (h // 2, w // 2)):
            assert sheet.holds(x + column, y + row) == mine[row, column]
            assert sheet.reaches(Rect(x + column, y + row, 1, 1)) == mine[row, column]
        assert not sheet.holds(x - 0.5, y) and not sheet.holds(x, y + h + BLOCK)
        assert sheet.reaches(Rect(x - 50, y - 50, w + 100, h + 100))


def test_a_piece_stays_the_same_until_something_happens_on_it():
    one, other = Rect(100, 100, 80, 110), Rect(400, 300, 80, 110)
    before = taken_apart(picture(one, other))
    known = list(before.all)
    assert len(known) == 2
    assert all(a is b for a, b in zip(taken_apart(picture(one, other), before).all, known, strict=True))

    moved = Rect(404, 300, 80, 110)
    now = taken_apart(picture(one, moved), before).all
    assert now[0] is known[0] and now[1] is not known[1]

    table = picture(one, moved)
    table[140:143, 120:122] = 0
    last = taken_apart(table, before).all
    assert last[0] is not known[0] and last[1] is now[1]


def test_a_change_beside_a_piece_is_none_of_its_business():
    """The smallest rectangle around it can hold other pieces, too."""
    down, across, inside = Rect(100, 100, 60, 300), Rect(100, 340, 400, 60), Rect(300, 120, 80, 110)
    sheets = taken_apart(picture(down, across, inside))
    corner, card = sheets.all
    assert corner.place.contains(*inside.center) and not corner.holds(*inside.center)
    taken_apart(picture(down, across, Rect(304, 124, 80, 110)), sheets)
    assert sheets.all[0] is corner and sheets.all[1] is not card


def things(sheets: Sheets, asked: list[list[Sheet]]):
    """Finds the middle of each piece, and notes for which ones it was asked."""

    def search(pieces):
        asked.append(list(pieces))
        for piece in pieces:
            yield Rect(round(piece.place.center[0]), round(piece.place.center[1]), 1, 1), piece.place

    return search


def test_only_what_is_new_is_searched():
    cards = [Rect(60 + 200 * n, 100, 80, 110) for n in range(3)]
    sheets, finds, asked = Sheets(), Finds(), []
    search = things(sheets, asked)

    def found(*there: Rect) -> set[Rect]:
        taken_apart(picture(*there), sheets)
        return set(finds.on(sheets, sheets.all, search))

    assert len(found(*cards)) == 3 and [len(pieces) for pieces in asked] == [3]
    assert len(found(*cards)) == 3 and len(asked) == 1  # nothing has happened
    moved = Rect(470, 130, 80, 110)
    assert len(found(*cards[:2], moved)) == 3 and [p.holds(*moved.center) for p in asked[-1]] == [True]
    assert len(found(*cards[:2])) == 2 and len(asked) == 2  # one has gone
    assert len(found(*cards[:2], moved)) == 3 and len(asked) == 3  # and come back


def test_what_was_found_is_kept_while_nobody_asks_for_it():
    cards = [Rect(60 + 200 * n, 100, 80, 110) for n in range(3)]
    sheets, finds, asked = taken_apart(picture(*cards)), Finds(), []
    search = things(sheets, asked)
    assert len(finds.on(sheets, sheets.all[:2], search)) == 2
    assert finds.on(sheets, [], search) == []
    assert len(finds.on(sheets, sheets.all, search)) == 3
    assert asked == [sheets.all[:2], sheets.all[2:]]


def test_what_lies_between_two_pieces_is_nothing():
    sheets, finds = taken_apart(picture(Rect(100, 100, 80, 110), Rect(300, 100, 80, 110))), Finds()

    def search(pieces):
        yield Rect(235, 150, 10, 10), "between them"
        yield Rect(130, 150, 10, 10), "on the first"

    assert finds.on(sheets, sheets.all, search) == ["on the first"]


@pytest.mark.parametrize("seed", range(8))
def test_pieces_are_shown_together_where_they_are(seed):
    table = picture(*near_by(6, 200 + seed), width=800 + seed % 5, height=600 + seed % 3)
    sheets = taken_apart(table)
    height, width = table.shape[:2]
    for some in (sheets.all, sheets.all[:1], sheets.all[1:]):
        part, where = sheets.together(some)
        assert part.shape == (where.h, where.w, 3)
        whole = np.zeros_like(table)
        for sheet in some:
            x, y, w, h = sheet.place.x, sheet.place.y, sheet.place.w, sheet.place.h
            whole[y : y + h, x : x + w] |= sheet.look
        assert where.right <= width and where.bottom <= height
        np.testing.assert_array_equal(part, whole[where.y : where.bottom, where.x : where.right])
        # Blocks begin at the same places as in the whole picture, turned either way.
        assert where.x % BLOCK == where.y % BLOCK == 0
        assert (width - where.right) % BLOCK == (height - where.bottom) % BLOCK == 0


class ThatSearchesAll(Recogniser):
    """Forgets what it has found in the picture before."""

    def observe(self, frame, t):
        self._sheets, self._upright = Sheets(), Finds()
        self._sideways = tuple(Finds() for _ in self._sideways)
        self._familiar._corners = Finds(), 0.0, None
        return super().observe(frame, t)


#: A seed, how many others play, whether it is the practice table, and how wide the window is.
GAMES = [
    (66, 1, True, 800),
    (181, 3, True, 1512),
    (263, 2, False, 1104),
    (264, 3, False, 1104),
    (269, 0, False, 800),
]


def moments_of(seed, seats, practice, width, *, step):
    how = {"look": themed_look("trainer", seed=seed, seats=seats)} if practice else {}
    size = width, round(width * (806 / 1512 if practice else 588 / 1104))
    scene = mock_scene(
        seed, seats=seats, size=size, rules=Rules(decks=6), rounds=2, decision_delay=0.5, **how
    )
    line, t = scene.timeline, 0.0
    zones = Calibration(Rect(0, 0, *size), line.dealer_zone, line.player_zone)
    while line.finished_at is None or t <= line.finished_at:
        line.advance(t)
        yield zones, t, scene.frame(t).copy()
        t += step


@pytest.mark.parametrize("game", GAMES)
def test_it_reads_the_same_as_if_it_searched_all_of_each_picture(game):
    quick = thorough = None
    lying = cards = 0
    for zones, t, frame in moments_of(*game, step=0.31):
        quick = quick or Recogniser(zones, built_in())
        thorough = thorough or ThatSearchesAll(zones, built_in())
        now, then = (reader.observe(frame, t).cards for reader in (quick, thorough))
        assert [(c.label, c.box, c.zone, c.turned, c.face) for c in now] == [
            (c.label, c.box, c.zone, c.turned, c.face) for c in then
        ], t
        assert [c.confidence for c in now] == pytest.approx([c.confidence for c in then], abs=1e-4)
        cards += len(now)
        lying += sum(c.turned for c in now)
    assert cards > 100
    assert lying > 10 or not game[2]


@pytest.fixture
def searches(monkeypatch):
    """What is searched for cards: the pixels of each part, for each picture. All but the first are turned parts."""
    search = recogniser_module.find_corners
    noted = []

    def noting(part, *more):
        noted[-1].append(part.shape[0] * part.shape[1])
        return search(part, *more)

    def play(*game):
        reader, size = None, 0
        for zones, t, frame in moments_of(*game, step=0.07):
            reader = reader or Recogniser(zones, built_in())
            noted.append([])
            reader.observe(frame, t)
            size = frame.shape[0] * frame.shape[1]
        return noted, size

    monkeypatch.setattr(recogniser_module, "find_corners", noting)
    return play


def test_it_searches_hardly_more_than_what_has_changed(searches):
    parts, size = searches(66, 1, True, 1104)
    assert len(parts) > 200
    assert sum(map(sum, parts)) < 0.25 * len(parts) * size


@pytest.mark.parametrize("game", [(269, 0, False, 800), (264, 3, False, 1104)])
def test_it_looks_for_cards_on_their_side_only_where_one_of_mine_can_lie(searches, game):
    """That takes twice as long as the search for the upright ones."""
    parts, _ = searches(*game)
    something_new = [each for each in parts if each]
    assert len(something_new) > 40
    assert sum(len(each) > 1 for each in something_new) < 0.3 * len(something_new)


def test_it_hardly_looks_for_them_among_the_cards_of_the_dealer_and_of_other_players(searches):
    """At the trainer's table these push a hand together when it gets its fifth card. So there is a lot of paper then on
    which nothing can be read, next to my box or in it. But no card lies on its side there."""
    parts, _ = searches(4_000_102, 3, True, 1512)
    something_new = [each for each in parts if each]
    assert len(something_new) > 150
    assert sum(len(each) > 1 for each in something_new) < 0.06 * len(something_new)


def test_a_card_on_its_side_is_read_although_something_on_it_looks_like_an_upright_one():
    """It flies in here, and does not lie on a card of mine yet. As it stands, its 5 reads as a 10."""
    zones, _, frame = next(m for m in moments_of(66, 1, True, 1104, step=0.07) if m[1] > 14.41)
    found = Recogniser(zones, built_in()).observe(frame, 0.0).cards
    assert [(c.label, c.box) for c in found if c.turned] == [("5", Rect(747, 338, 45, 37))]


@pytest.mark.parametrize("game", [GAMES[0], GAMES[1], GAMES[3]])
def test_corners_are_found_piece_by_piece_as_in_the_whole_picture(game):
    reader, seen, prints = None, 0, set()
    for zones, t, frame in moments_of(*game, step=0.31):
        reader = reader or Recogniser(zones, built_in())
        reader.observe(frame, t)
        familiar, dark = reader._familiar, darkness_image(frame)
        if familiar._print is None:
            continue
        found = familiar._possible(dark, reader._sheets, familiar._print)
        whole = sorted(set(_corners(dark, familiar._paper, familiar._print)))
        # The end of a thin white line can look like the corner of a card too, but there is no paper.
        assert found == [c for c in whole if any(sheet.holds(*c) for sheet in reader._sheets.all)], t
        seen += len(found)
        prints.add(familiar._print)
    assert seen > 100
    assert len(prints) > 1  # it gets to know the cards better while it watches

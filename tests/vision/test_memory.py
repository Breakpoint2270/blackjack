"""Is it noticed when the table cannot be seen or has been moved, and is it found again, exactly?"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.vision.memory import TableLook, TableMemory
from blackjack_coach.vision.mock.play import mock_scene

WIDTH, HEIGHT = 1100, 720
WAS = (WIDTH, HEIGHT)  # the table in the middle of a picture three times as wide and high
FELT = (55, 95, 20)


@dataclass(frozen=True)
class Moment:
    picture: np.ndarray
    t: float
    cards: list[Rect]


def round_of(seed: int) -> list[Moment]:
    """Two rounds at a table that nobody moves: every fifth picture."""
    scene = mock_scene(seed, rounds=2, animated=True, size=(WIDTH, HEIGHT))
    line, moments, t = scene.timeline, [], 0.0
    while line.finished_at is None or t <= line.finished_at:
        line.advance(t)
        cards = [Rect(*map(round, card.face)) for card in scene.cards_at(t)]
        moments.append(Moment(scene.frame(t).copy(), t, cards))
        t += 1 / 3
    return moments


@pytest.fixture(scope="module", params=[2_900_600, 2_900_601, 2_900_602, 2_900_603])
def game(request) -> list[Moment]:
    return round_of(request.param)


@pytest.fixture(scope="module")
def moment() -> Moment:
    """The middle of a round."""
    moments = round_of(2_900_600)
    return next(m for m in moments[len(moments) // 3 :] if len(m.cards) >= 3)


def desk(table: np.ndarray | None, dx: int = 0, dy: int = 0) -> np.ndarray:
    """The wider picture, with icons and other windows, and the table so far from its old place."""
    chance = np.random.default_rng(7)
    desk = np.full((3 * HEIGHT, 3 * WIDTH, 3), (120, 90, 60), np.uint8)
    for x, y in chance.integers(0, (3 * WIDTH, 3 * HEIGHT), (150, 2)).tolist():
        cv2.rectangle(desk, (x, y), (x + 48, y + 48), chance.integers(0, 256, 3).tolist(), -1)
        cv2.putText(desk, "Holiday 2024", (x - 20, y + 70), 0, 0.5, (255, 255, 255), 1)
    if table is not None:
        put(desk, table, WAS[0] + dx, WAS[1] + dy)
    return desk


def put(picture: np.ndarray, thing: np.ndarray, x: int, y: int) -> None:
    left, top = max(0, x), max(0, y)
    right, bottom = min(picture.shape[1], x + thing.shape[1]), min(picture.shape[0], y + thing.shape[0])
    if left < right and top < bottom:
        picture[top:bottom, left:right] = thing[top - y : bottom - y, left - x : right - x]


def region(desk: np.ndarray) -> np.ndarray:
    return desk[HEIGHT : 2 * HEIGHT, WIDTH : 2 * WIDTH].copy()


def letter(width: int, height: int) -> np.ndarray:
    """The window of another program."""
    window = np.full((height, width, 3), 240, np.uint8)
    for y in range(24, height, 24):
        cv2.putText(window, "Please find the minutes attached. " * 4, (12, y), 0, 0.5, (30, 30, 30), 1)
    return window


def memory_of(*moments: Moment) -> TableMemory:
    memory = TableMemory()
    for moment in moments:
        assert memory.in_place(moment.picture)
        memory.remember(moment.picture, moment.t, moment.cards)
    return memory


MOVES = [
    (1, 1),
    (-3, 2),
    (7, 0),
    (0, -6),
    (150, 60),
    (-420, 0),
    (0, 300),
    (-700, -500),
    (900, 100),
    (333, -611),
]


def test_a_table_that_is_played_at_does_not_move(game):
    memory_of(*game)


@pytest.mark.parametrize("move", MOVES)
def test_a_moved_window_is_noticed_and_found_exactly(game, move):
    middle = len(game) // 2
    memory = memory_of(game[middle])
    # The window is moved in the middle of the game, so another card may have come.
    now = desk(game[middle + 1].picture, *move)
    assert not memory.in_place(region(now))
    assert memory.find(now, WAS) == (WAS[0] + move[0], WAS[1] + move[1])


def test_after_a_move_its_new_place_is_where_it_belongs(moment):
    memory = memory_of(moment)
    assert memory.find(desk(moment.picture, 200, -80), WAS) == (WAS[0] + 200, WAS[1] - 80)
    assert memory.in_place(moment.picture)


def test_a_new_deal_and_a_move_at_the_same_time():
    game = round_of(2_900_602)
    memory = memory_of(*game[: len(game) // 4])
    now = desk(game[-1].picture, -260, 140)
    assert not memory.in_place(region(now))
    assert memory.find(now, WAS) == (WAS[0] - 260, WAS[1] + 140)


def test_our_own_windows_may_cover_a_part_of_it(moment):
    ours = Rect(WAS[0] + 300 + WIDTH - 280, WAS[1], 280, HEIGHT)
    memory = memory_of(moment)
    now = desk(moment.picture, 300, 50)
    now[ours.y : ours.bottom, ours.x : ours.right] = 64
    assert memory.find(now, WAS, [ours]) == (WAS[0] + 300, WAS[1] + 50)


def test_our_own_windows_are_not_a_part_of_the_table(moment):
    """A panel that stands on the table and stays when the table moves is no sign that it is still there."""
    ours = Rect(100, 60, 330, 560)
    panel = np.random.default_rng(3).integers(0, 256, (ours.h, ours.w, 3), dtype=np.uint8)

    def with_panel(picture: np.ndarray) -> np.ndarray:
        picture = picture.copy()
        put(picture, panel, ours.x, ours.y)
        return picture

    memory = TableMemory()
    memory.remember(with_panel(moment.picture), 0.0, [], [ours])
    assert not memory.in_place(with_panel(region(desk(moment.picture, 60, 35))), [ours])


# -- Other windows --


@pytest.mark.parametrize("size", [(0.4, 0.95), (0.6, 0.8), (0.9, 0.9), (1.1, 1.1), (0.35, 0.4)])
@pytest.mark.parametrize("way", [(1, 0), (-1, 0), (0, 1)])
def test_a_window_that_is_dragged_over_the_table_is_not_followed(game, size, way):
    """It lies there for a long time, and then it moves. The table does not."""
    middle = len(game) // 2
    memory, moment = memory_of(*game[:middle]), game[middle]
    window = letter(round(size[0] * WIDTH), round(size[1] * HEIGHT))
    x, y = (WIDTH - window.shape[1]) // 2, (HEIGHT - window.shape[0]) // 2
    for step in (0,) * 5 + tuple(range(1, 13)):
        now = desk(moment.picture)
        put(now, window, WAS[0] + x + 100 * step * way[0], WAS[1] + y + 100 * step * way[1])
        table = region(now)
        if memory.in_place(table):
            memory.remember(table, moment.t + 2 * step, moment.cards)
        else:
            assert memory.find(now, WAS) in (None, WAS)
    assert memory.in_place(moment.picture)


def test_what_lies_over_the_table_for_a_while_does_not_become_a_part_of_it(moment):
    memory, covered = memory_of(moment), moment.picture.copy()
    put(covered, letter(WIDTH // 2, HEIGHT), 0, 0)
    for n in range(20):
        assert memory.in_place(covered)
        memory.remember(covered, moment.t + n, [])
    nothing_else = region(desk(None))
    put(nothing_else, letter(WIDTH // 2, HEIGHT), 0, 0)
    assert not memory.in_place(nothing_else)


def test_what_was_under_a_card_at_first_is_learned_later(moment):
    """Otherwise a table that was full of cards at first could hardly be told."""
    left = Rect(0, 0, WIDTH - 200, HEIGHT)
    memory = TableMemory()
    memory.remember(moment.picture, 0.0, [left])
    memory.remember(moment.picture, 1.5, [])
    now = moment.picture.copy()
    now[:, WIDTH - 200 :] = 64
    assert memory.in_place(now)


def test_a_closed_window_is_not_found(game):
    memory = memory_of(*game[: len(game) // 2])
    empty = desk(None)
    assert not memory.in_place(region(empty))
    assert memory.find(empty, WAS) is None


def test_the_place_of_a_card_is_bare_or_something_else_lies_there(moment):
    known = TableMemory()
    card = Rect(300, 300, 70, 100)
    assert not known.laid_over(moment.picture)(card), "nobody knows what it looks like there"
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    known.remember(felt, 0.0)
    assert not known.laid_over(felt)(card)
    covered = felt.copy()
    put(covered, letter(500, 500), 200, 200)
    assert known.laid_over(covered)(card)
    assert not known.laid_over(covered)(Rect(800, 300, 70, 100))
    assert known.laid_over(felt, [Rect(200, 200, 500, 500)])(card), "our own windows lie there, too"


def test_a_window_is_noticed_where_cards_have_lain_since_the_watching_began():
    """Nobody has seen the table there yet. But it can hardly look like a window that reaches far beyond that place."""
    felt = (
        np.full((HEIGHT, WIDTH, 3), FELT, np.float32) * np.linspace(0.7, 1.3, WIDTH)[None, :, None]
    ).astype(np.uint8)
    cards = [Rect(300 + 30 * n, 400 - 12 * n, 70, 100) for n in range(3)]
    dealt = felt.copy()
    for card in cards:
        put(dealt, np.full((card.h, card.w, 3), 250, np.uint8), card.x, card.y)
    known = TableMemory()
    known.remember(dealt, 0.0, cards)
    over, half_over, face_down = dealt.copy(), dealt.copy(), felt.copy()
    put(over, letter(600, 300), 100, 300)
    put(half_over, letter(600, 300), 100, 130)
    put(face_down, np.full((100, 70, 3), (150, 60, 40), np.uint8), 310, 396)
    for card in cards:
        assert known.laid_over(over)(card)
        assert known.laid_over(half_over)(card), "its rank is covered, and the rest of it can be seen"
        assert not known.laid_over(felt)(card)
        assert not known.laid_over(face_down)(card)


def test_a_card_that_lies_there_now_is_nothing_strange():
    """The next cards may be a little further to the left, on the place where the last one was."""
    known = TableMemory()
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    known.remember(felt, 0.0)
    was, now, next_ = Rect(300, 300, 70, 100), Rect(260, 300, 70, 100), Rect(340, 300, 70, 100)
    dealt = felt.copy()
    for card in (now, next_):
        put(dealt, np.full((card.h, card.w, 3), 250, np.uint8), card.x, card.y)
    assert known.laid_over(dealt)(was)
    assert not known.laid_over(dealt, cards=[now, next_])(was)


@pytest.mark.parametrize("x, y", [(300, 300), (275, 296), (330, 305)])
def test_a_card_lying_face_down_covers_nothing(x, y):
    """The dealer's hole card is dealt onto, or half onto, the place of a card of the round before. It was taken to
    be lying on that card, so the old round seemed to be there still, and the new cards were not counted."""
    known = TableMemory()
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    known.remember(felt, 0.0)
    was, up_card = Rect(300, 300, 70, 100), Rect(150, 300, 70, 100)
    dealt = felt.copy()
    put(dealt, np.full((100, 70, 3), (150, 60, 20), np.uint8), x, y)
    put(dealt, np.full((100, 70, 3), 250, np.uint8), up_card.x, up_card.y)
    assert not known.laid_over(dealt, cards=[up_card])(was)
    put(dealt, letter(220, 160), 240, 270)
    assert known.laid_over(dealt, cards=[up_card])(was), "a window is larger than a card"


@pytest.mark.parametrize("paper", [245, 40])
def test_what_lay_there_at_first_was_no_part_of_the_table_if_a_card_lies_there(moment, paper):
    """The watching began while another window lay over the table."""
    known, card = TableMemory(), moment.cards[-1]
    window = np.full((400, 500, 3), paper, np.uint8)
    x, y = card.x - 200, card.y - 150
    covered = moment.picture.copy()
    put(covered, window, x, y)
    known.remember(covered, 0.0)
    bare = moment.picture.copy()
    put(
        bare, np.full((card.h, card.w, 3), moment.picture[card.y - 12, card.x - 12], np.uint8), card.x, card.y
    )
    assert known.laid_over(bare)(card), "that is what was learned"
    for n in range(1, 4):
        known.remember(moment.picture, float(n), moment.cards)
    known.remember(bare, 4.0)
    assert not known.laid_over(bare)(card)
    assert known.laid_over(covered)(card)


@pytest.mark.parametrize("size", [(0.4, 0.95), (0.6, 0.8), (0.9, 0.9), (0.35, 0.4)])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("step", [0, 60, 230])
def test_a_window_that_lay_over_the_table_at_first_is_forgotten_when_it_goes(game, size, dark, step):
    """The watching began while it lay there. Once it has been dragged aside, perhaps not in one go, nothing of it is
    taken for a part of the table any more."""
    table = game[len(game) // 2]
    window = letter(round(size[0] * WIDTH), round(size[1] * HEIGHT))
    window = np.where(window < 128, 220, 45).astype(np.uint8) if dark else window
    x, y = (WIDTH - window.shape[1]) // 2, (HEIGHT - window.shape[0]) // 2
    known = TableMemory()
    for n, way in enumerate((0, step)):
        covered = table.picture.copy()
        put(covered, window, x + way, y)
        known.remember(covered, float(n))
    known.remember(table.picture, 2.0, table.cards)
    look = known.look
    assert look is not None
    assert (look.picture[look.known] == table.picture[look.known]).all()
    assert look.known.mean() > 0.7


def test_a_window_that_was_there_at_first_does_not_lead_to_the_table_when_it_comes_back(moment):
    """It lay over the table when the watching began. Then it was dragged aside. Now it lies over the table again, but
    at another place, and hides most of what is printed there. The table has not gone where that window has."""
    window, known = letter(700, 560), TableMemory()
    for n, place in enumerate(((50, 60), (WIDTH, 60), (200, 130))):
        now = desk(moment.picture)
        put(now, window, WAS[0] + place[0], WAS[1] + place[1])
        if known.in_place(region(now)):
            known.remember(region(now), float(n), moment.cards if n == 1 else [])
    now[WAS[1] - 40 : WAS[1] + 130, WAS[0] : WAS[0] + WIDTH] = 64  # and something else hides the rest
    assert known.find(now, WAS) in (None, WAS)


def test_it_is_asked_once_whether_it_is_the_table_when_half_of_its_print_has_gone(moment):
    """It takes a while to find out, and this is called for every picture."""
    memory, asked = memory_of(moment), []

    def says(answer: bool):
        return lambda: asked.append(answer) or answer

    half = moment.picture.copy()
    half[:, WIDTH * 2 // 5 :] = letter(WIDTH, HEIGHT)[:, WIDTH * 2 // 5 :]
    assert memory.in_place(moment.picture, (), says(False))
    assert not memory.in_place(half, (), says(False))
    for _ in range(3):
        assert memory.in_place(half, (), says(True))
    assert asked == [False, True]
    assert memory.in_place(moment.picture, (), says(False))
    assert not memory.in_place(half, (), says(False))


def test_a_table_with_very_little_of_its_print_left_is_doubted_only_once(moment):
    """The first cards of a round may come with other words on the table. A moment later, all of its cards lie there."""
    pictures = []
    for left in range(WIDTH // 2, 0, -10):
        pictures.append(moment.picture.copy())
        pictures[-1][:, left:] = letter(WIDTH, HEIGHT)[:, left:]
    trying = memory_of(moment)
    little = next(picture for picture in pictures if not trying.in_place(picture))
    memory, asked = memory_of(moment), []
    assert memory.find(desk(little), WAS, (), lambda: asked.append(True) or True) == WAS and asked
    assert memory.in_place(little, (), lambda: False)


@pytest.mark.parametrize("left", [50, 550])
def test_a_window_in_the_colour_of_the_rim_is_not_taken_for_the_table(game, left):
    """It hides the felt up to its rim. That looks as if the felt had been a window that has gone. But cards have lain
    there, and cards lie on the table."""
    moment = max(game, key=lambda moment: len(moment.cards))
    table = moment.picture.copy()
    table[:50] = table[-50:] = table[:, :50] = table[:, -50:] = 45  # its rim
    known = memory_of(Moment(table, 0.0, moment.cards))
    window = np.where(letter(WIDTH - 50 - left, HEIGHT - 100) < 128, 220, 45).astype(np.uint8)
    covered = table.copy()
    put(covered, window, left, 50)
    for n in range(1, 4):
        known.remember(covered, float(n), [card for card in moment.cards if card.right < left])
    look = known.look
    assert (look.picture[look.known] == table[look.known]).all()


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_cards_that_stick_out_from_under_a_window_do_not_prove_that_it_is_the_table(game, share):
    """It lay there at first, and only the upper part of some cards could be seen. Then it was closed."""
    table = max(game, key=lambda moment: len(moment.cards))
    top = min(card.y for card in table.cards) + round(share * table.cards[0].h)
    covered = table.picture.copy()
    put(covered, letter(WIDTH - 200, HEIGHT - top), 100, top)
    known = TableMemory()
    known.remember(covered, 0.0, [Rect(c.x, c.y, c.w, top - c.y) for c in table.cards if c.y < top])
    known.remember(table.picture, 1.0, [])
    look = known.look
    assert (look.picture[look.known] == table.picture[look.known]).all()


def test_what_lies_beside_a_card_does_not_become_a_part_of_the_table(moment):
    """Its edge may be right beside the card. That is not all around it."""
    known, card = memory_of(moment), moment.cards[-1]
    covered = moment.picture.copy()
    put(covered, letter(500, 400), card.right + 2, card.y - 150)
    for n in range(1, 4):
        known.remember(covered, moment.t + n, [card])
    assert known.laid_over(covered)(Rect(card.right + 40, card.y, card.w, card.h))


def test_a_message_above_the_cards_does_not_become_a_part_of_the_table():
    """A result comes up above the cards of a round, and of each card only the upper part is told. Neither the message
    nor the rest of the cards was there before them, and both will be gone again: the window can still be found."""
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    for x, y, text in ((420, 200, "BLACKJACK PAYS 3 TO 2"), (900, 30, "Shoe 1"), (40, 690, "HIT")):
        cv2.putText(felt, text, (x, y), 0, 0.8, (60, 190, 230), 2)
    cards = [Rect(455 + 100 * n, 360, 95, 98) for n in range(2)]  # they are 132 high
    message = felt.copy()
    for card in cards:
        put(message, np.full((132, card.w, 3), 250, np.uint8), card.x, card.y)
    put(message, np.full((90, 420, 3), (25, 22, 20), np.uint8), 340, 255)
    cv2.putText(message, "DEALER WINS", (395, 315), 0, 1.5, (110, 220, 255), 3)
    known = TableMemory()
    known.remember(felt, 0.0)
    for n in range(1, 4):
        known.remember(message, float(n), cards)
    known.remember(felt, 4.0)
    assert known.find(desk(felt, 150, 60), WAS) == (WAS[0] + 150, WAS[1] + 60)


@pytest.mark.parametrize("corner", [(330, 250), (420, 330), (150, 120)])
def test_what_comes_to_light_under_a_window_is_not_learned(corner):
    """The cards that lay there when the watching began have hidden a part of the table ever since. If a window then
    lies over them and around, what is seen at their places is that window. It must not be taken for the table, or
    that window, and others like it, would not be seen to lie there."""
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    for x, y, text in ((420, 200, "BLACKJACK PAYS 3 TO 2"), (900, 30, "Shoe 1"), (40, 690, "HIT")):
        cv2.putText(felt, text, (x, y), 0, 0.8, (60, 190, 230), 2)
    cards = [Rect(455 + 100 * n, 360, 95, 132) for n in range(2)]
    dealt = felt.copy()
    for card in cards:
        put(dealt, np.full((card.h, card.w, 3), 250, np.uint8), card.x, card.y)
    covered = dealt.copy()
    put(covered, letter(600, 360), *corner)
    known = TableMemory()
    known.remember(dealt, 0.0, cards)
    known.remember(covered, 1.0)
    known.remember(felt, 2.0)
    assert known.laid_over(covered)(cards[0])
    assert not known.laid_over(felt)(cards[0])


def test_a_window_is_not_followed_while_the_cards_still_lie_there(moment):
    """What was learned is the look of a window that lay over the table, except for three cards beside it."""
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    cards = [Rect(60 + 90 * n, 560, 70, 100) for n in range(3)]
    for n, card in enumerate(cards):
        put(felt, np.full((card.h, card.w, 3), 250, np.uint8), card.x, card.y)
        cv2.putText(felt, "AK7"[n] * 2, (card.x + 6, card.y + 60), 0, 1.5, (20, 20, 20), 3)
    covered = felt.copy()
    put(covered, letter(WIDTH, 500), 0, 0)
    known = TableMemory()
    known.remember(covered, 0.0, cards)
    dragged = desk(felt)
    put(dragged, letter(WIDTH, 500), WAS[0] + 700, WAS[1] - 300)
    assert known.find(dragged, WAS) in (None, WAS)


def test_a_card_that_lay_face_down_when_the_watching_began_is_no_cover_once_it_is_gone():
    """The watching began in the middle of a round. Nothing is reported about the dealer's card that lies face down,
    so it was taken for a part of the table. The felt is lighter on one side, as on many tables."""
    known = TableMemory()
    felt = (
        np.full((HEIGHT, WIDTH, 3), FELT, np.float32) * np.linspace(0.7, 1.3, WIDTH)[None, :, None]
    ).astype(np.uint8)
    back = Rect(300, 300, 70, 100)
    dealt = felt.copy()
    put(dealt, np.full((back.h, back.w, 3), (150, 60, 40), np.uint8), back.x, back.y)
    known.remember(dealt, 0.0)
    assert not known.laid_over(felt)(back), "there is bare felt now"
    over = felt.copy()
    put(over, letter(200, 200), 240, 250)
    assert known.laid_over(over)(back), "another window is still seen"
    assert known.laid_over(felt, [Rect(200, 200, 300, 300)])(back), "so are our own windows"


# -- Another table --


@pytest.fixture(scope="module", params=[2_900_701, 2_900_702, 2_900_720])
def another_table(request) -> np.ndarray:
    """Another blackjack game with its first cards, in the same window."""
    scene, t = mock_scene(request.param, rounds=1, size=(WIDTH, HEIGHT)), 0.0
    while sum(card.resting for card in scene.cards_at(t)) < 4:
        t += 0.2
        scene.timeline.advance(t)
    return scene.frame(t)


def test_another_table_is_not_taken_for_this_one_because_some_of_its_print_fits(game, another_table):
    """It has words and lines, too, and among thousands of details some always look the same. One table out of eight was
    taken for mine, or for mine in the dark, and the cards on it were counted."""
    memory = memory_of(*game[: len(game) // 2 + 1])
    assert not memory.in_place(another_table)
    assert memory.find(desk(another_table), WAS) is None
    assert memory.in_place(game[len(game) // 2].picture)


# -- A table that looks different --


def test_a_table_that_gets_dark_for_a_message_has_not_moved(moment):
    memory = memory_of(moment)
    dark = (moment.picture * 0.4).astype(np.uint8)
    cv2.rectangle(dark, (300, 280), (800, 440), (240, 240, 240), -1)
    cv2.putText(dark, "SHUFFLING", (380, 380), 0, 2, (10, 10, 10), 4)
    for picture in (dark, dark, moment.picture, moment.picture):
        assert memory.in_place(picture) or memory.find(desk(picture), WAS) == WAS
        memory.remember(picture, moment.t + 1, moment.cards)
    assert memory.in_place(moment.picture)


def behind_a_start_page(picture: np.ndarray) -> np.ndarray:
    """The table is dark, and a large box with a welcome lies over the middle of it."""
    page = (picture * 0.45).astype(np.uint8)
    x, y, w, h = round(0.28 * WIDTH), round(0.2 * HEIGHT), round(0.44 * WIDTH), round(0.6 * HEIGHT)
    page[y : y + h, x : x + w] = 245
    lines = (
        "Welcome to Blackjack!",
        "6 decks, blackjack pays 3 to 2",
        "Dealer stands on soft 17",
        "START GAME",
    )
    for n, line in enumerate(lines):
        cv2.putText(page, line, (x + 30, y + 50 + 60 * n), 0, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    return page


@pytest.mark.parametrize("cards", [False, True])
def test_a_table_that_was_chosen_behind_a_start_page_is_there_when_that_goes(game, cards):
    """Nothing of it looks as before. What has nothing to do with the page is brighter now, all by the same factor."""
    first, now = game[0].picture, next(m for m in game if len(m.cards) >= 2) if cards else game[0]
    memory = memory_of(Moment(behind_a_start_page(first), 0.0, []))
    assert not memory.in_place(now.picture)
    assert memory.find(desk(now.picture), WAS) == WAS
    memory.remember(now.picture, 1.0, now.cards)
    for moment in game:
        assert memory.in_place(moment.picture)
        memory.remember(moment.picture, moment.t + 1.0, moment.cards)


def test_behind_a_start_page_another_table_is_not_mine(game):
    memory = memory_of(Moment(behind_a_start_page(game[0].picture), 0.0, []))
    for seed in (2_900_610, 2_900_611, 2_900_612):
        other = round_of(seed)[0].picture
        assert not memory.in_place(other) and memory.find(desk(other), WAS) is None


def look_at(memory: TableMemory, *moments: Moment) -> None:
    """The table stays where it is."""
    for moment in moments:
        assert memory.in_place(moment.picture) or memory.find(desk(moment.picture), WAS) == WAS
        memory.remember(moment.picture, moment.t, moment.cards)


def in_another_colour(moment: Moment, bright: float) -> Moment:
    """The table has got another felt."""
    picture = np.clip(moment.picture[:, :, ::-1] * bright, 0, 255).round().astype(np.uint8)
    for card in moment.cards:
        part = np.s_[card.y : card.bottom, card.x : card.right]
        picture[part] = moment.picture[part]
    return replace(moment, picture=picture)


@pytest.mark.parametrize(
    "bright, cards", [(1.0, False), (1.0, True), (0.9, False), (0.5, False), (1.6, True)]
)
def test_a_table_with_another_felt_is_not_covered_by_anything(game, bright, cards):
    """What is known of it is from another day, or the player has just chosen another felt. Everything on it seemed to be
    covered by something, so the end of a round was not noticed."""
    memory = memory_of(*game[:3])
    places = [card for moment in game for card in moment.cards]
    some = [
        moment for moment in game[3:] if (len(moment.cards) >= 3) == cards and (cards or not moment.cards)
    ]
    for n in range(3):
        now = replace(in_another_colour(some[0], bright), t=game[-1].t + 30 * n)
        look_at(memory, now)
    assert not any(memory.laid_over(now.picture, cards=now.cards)(place) for place in places)
    covered = now.picture.copy()
    put(covered, letter(WIDTH, 300), 0, 200)
    lower = [place for place in places if place.y >= 200 and place.bottom <= 500]
    assert all(map(memory.laid_over(covered), lower))


def test_a_table_that_stays_dark_has_got_another_look(moment):
    """No message is shown for so long. It could not be found any more when its window was moved."""
    memory = memory_of(moment)
    dark = np.round(moment.picture * 0.5).astype(np.uint8)
    look_at(memory, *(Moment(dark, moment.t + n, moment.cards) for n in range(1, 60)))
    assert not memory.dark
    assert not memory.in_place(region(desk(dark, 150, 60)))
    assert memory.find(desk(dark, 150, 60), WAS) == (WAS[0] + 150, WAS[1] + 60)
    look_at(memory, *(Moment(moment.picture, moment.t + n, moment.cards) for n in range(60, 63)))
    assert not memory.dark
    assert memory.find(desk(moment.picture, 150, 60), WAS) == (WAS[0] + 150, WAS[1] + 60)


def test_a_table_without_print_is_told_by_its_colour_and_its_cards():
    felt = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    memory = TableMemory()
    memory.remember(felt, 0.0)
    assert memory.in_place(felt)
    assert not memory.in_place(region(desk(None)))
    assert memory.find(desk(None), WAS) is None


def with_words(*words: str) -> np.ndarray:
    table = np.full((HEIGHT, WIDTH, 3), FELT, np.uint8)
    for n, word in enumerate(words):
        cv2.putText(table, word, (200 + 400 * n, 420), 0, 0.8, (220, 220, 220), 2)
    return table


@pytest.mark.parametrize("move", [(8, 3), (-11, -5), (400, -90)])
@pytest.mark.parametrize("cards", [[], [Rect(300, 100, 70, 100), Rect(380, 100, 70, 100)]])
def test_a_little_print_is_enough_if_all_of_it_is_found(move, cards):
    """Even if the next cards are dealt at the same time."""
    memory, table = TableMemory(), with_words("INSURANCE", "PAYS 2 TO 1")
    memory.remember(table, 0.0)
    dealt = table.copy()
    for card in cards:
        put(dealt, letter(card.w, card.h), card.x, card.y)
    memory.remember(dealt, 1.5, cards)
    now = desk(table, *move)
    assert not memory.in_place(region(now))
    assert memory.find(now, WAS) == (WAS[0] + move[0], WAS[1] + move[1])


@pytest.mark.parametrize("move", [(28, 18), (-30, -9), (400, -90)])
def test_a_little_print_is_found_although_other_cards_lie_there_now(move):
    """A window that stops a short step further on, while the round is cleared and the next card is dealt on a part
    of the print: most of the print is there, to the letter, and nothing of it at the old place."""
    table = with_words("INSURANCE", "PAYS 2 TO 1")
    cv2.putText(table, "DEALER STANDS", (200, 120), 0, 0.8, (220, 220, 220), 2)
    memory = TableMemory()
    memory.remember(table, 0.0)
    played, cards = table.copy(), [Rect(300, 500, 70, 100), Rect(700, 150, 70, 100)]
    for card in cards:
        put(played, letter(card.w, card.h), card.x, card.y)
    memory.remember(played, 1.5, cards)
    dealt = table.copy()
    put(dealt, letter(190, 90), 590, 370)  # on the second line
    now = desk(dealt, *move)
    assert not memory.in_place(region(now))
    assert memory.find(now, WAS) == (WAS[0] + move[0], WAS[1] + move[1])


def test_a_little_print_that_changes_is_looked_for_only_once():
    memory, table = TableMemory(), with_words("PLACE YOUR BETS", "PLEASE")
    memory.remember(table, 0.0)
    other = with_words("NO MORE BETS")
    assert not memory.in_place(other)
    assert memory.find(desk(other), WAS) == WAS
    assert memory.in_place(other) and memory.in_place(other)


def test_another_size_is_another_table(moment):
    smaller = moment.picture[:500, :800]
    assert memory_of(moment).in_place(smaller)
    memory = memory_of(moment)
    memory.remember(smaller, moment.t + 5)
    assert memory.in_place(smaller)


def test_what_was_forgotten_is_not_looked_for(moment):
    memory = memory_of(moment)
    memory.forget()
    assert memory.find(desk(moment.picture, 50, 50), WAS) is None
    other = region(desk(None))
    assert memory.in_place(other)
    memory.remember(other, 0.0)
    assert not memory.in_place(moment.picture)


def test_a_tiny_region_is_no_problem():
    wide = np.random.default_rng(1).integers(0, 256, (180, 180, 3), dtype=np.uint8)
    memory = TableMemory()
    memory.remember(wide[60:120, 60:120].copy(), 0.0, [Rect(-5, -5, 3, 3), Rect(58, 58, 40, 40)])
    memory.in_place(wide[:60, :60])
    memory.find(wide, (60, 60))
    assert not memory.laid_over(wide[60:120, 60:120])(Rect(70, 70, 5, 5))


def test_what_the_table_looks_like_is_known_to_the_next_memory(moment):
    """So that the app knows its table again on another day, wherever that is by then."""
    assert TableMemory().look is None
    look = memory_of(moment).look
    assert look is not None and look.picture.shape == moment.picture.shape
    assert not look.known[moment.cards[0].y + 5, moment.cards[0].x + 5], "nobody knows what is under a card"
    memory = TableMemory(look)
    assert memory.in_place(moment.picture)
    assert not memory.in_place(region(desk(None)))
    assert memory.find(desk(moment.picture, 90, -60), WAS) == (WAS[0] + 90, WAS[1] - 60)


def test_a_table_is_found_where_nobody_knows_its_old_place(moment):
    """On another screen, which the picture is of."""
    memory = memory_of(moment)
    x, y = WAS[0] + 90, WAS[1] - 60
    assert memory.find(desk(moment.picture, 90, -60), None) == (x, y)
    assert memory.find(desk(None), None) is None and not memory.dark
    dark = desk((moment.picture * 0.5).astype(np.uint8), 90, -60)
    assert memory.find(dark, None) is None and not memory.dark, "that is only told at its place"


def test_a_look_says_nothing_if_hardly_anything_is_printed_on_the_table():
    memory = TableMemory()
    memory.remember(np.full((HEIGHT, WIDTH, 3), FELT, np.uint8), 0.0)
    assert memory.look is None


def test_a_look_can_be_kept_in_a_file(moment):
    look = memory_of(moment).look
    again = TableLook.from_png(look.as_png())
    assert np.array_equal(again.known, look.known)
    assert np.array_equal(again.picture[look.known], look.picture[look.known])


@pytest.mark.parametrize("damaged", [b"", b"no picture", None])
def test_a_damaged_file_says_nothing(moment, damaged):
    content = memory_of(moment).look.as_png()[:900] if damaged is None else damaged
    assert TableLook.from_png(content) is None


def test_a_picture_without_the_known_part_is_no_look(moment):
    ok, plain = cv2.imencode(".png", moment.picture)
    assert ok and TableLook.from_png(plain.tobytes()) is None

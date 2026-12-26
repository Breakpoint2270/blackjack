"""Whose card is whose, told by where the cards lie: the dealer's above, the players' below."""

from dataclasses import replace

import numpy as np
import pytest

from blackjack_coach.interfaces import Calibration, DetectedCard, Rect, Rules, Zone
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision.reader import CardReader
from blackjack_coach.vision.rows import look_at, misplaced, rows, zones_for

DEALER, MINE = (0.15, 0.02, 0.85, 0.42), (0.25, 0.50, 0.75, 0.98)


def card(label: str, x: int, y: int, h: int = 44, zone: Zone = Zone.OTHER) -> DetectedCard:
    return DetectedCard(Rect(x, y, 36, h), label, 1.0, zone)


def whose(cards, table: tuple[int, int], zones) -> list[tuple[str, Zone]]:
    width, height = table
    calibration = Calibration(Rect(0, 0, width, height), *zones)
    return [(c.label, calibration.zone_at(c.box.center[0] / width, c.box.center[1] / height)) for c in cards]


#: Where the ranks were in a recording of a simulator, on a screen of 2540 x 1510 pixels.
RECORDED = [card("9", 1152, 874), card("2", 1154, 614), card("A", 1262, 874)]
RIGHT = [("9", Zone.PLAYER), ("2", Zone.DEALER), ("A", Zone.PLAYER)]


@pytest.mark.parametrize(
    "table",
    [
        Rect(0, 0, 2540, 1510),  # the whole screen
        Rect(380, 360, 1780, 820),  # around the felt
        Rect(0, 0, 2540, 1000),  # a box that ends soon below my cards
        Rect(1000, 560, 500, 420),  # tightly around the cards
    ],
)
def test_the_boxes_offered_for_the_recorded_table_fit_it(table):
    cards = [replace(c, box=Rect(c.box.x - table.x, c.box.y - table.y, c.box.w, c.box.h)) for c in RECORDED]
    zones = zones_for(cards, (table.w, table.h), DEALER, MINE)
    assert whose(cards, (table.w, table.h), zones) == RIGHT


def test_rows_are_told_apart_by_more_than_a_staircase():
    """Cards of one hand are often laid a little lower, each, than the one before."""
    staircase = [card("5", 300 + 60 * n, 800 + 55 * n) for n in range(6)]
    dealer = [card("2", 600, 200), card("K", 690, 204)]
    assert [[c.label for c in row] for row in rows(dealer + staircase)] == [["2", "K"], ["5"] * 6]


@pytest.mark.parametrize(
    "cards",
    [
        [],
        [card("2", 1154, 614)],  # only the dealer's: whose row it is cannot be told
        [card("9", 1152, 874), card("A", 1262, 878)],
        # Somebody sits as high as the dealer, far to the side.
        [card("2", 1154, 614), card("7", 2300, 610), card("9", 1152, 874)],
        # Only somebody else has been dealt a card high up, to the side.
        [card("7", 2300, 610), card("9", 1152, 874)],
    ],
)
def test_no_boxes_are_offered_where_the_cards_do_not_tell(cards):
    assert zones_for(cards, (2540, 1510), DEALER, MINE) is None


def test_the_boxes_are_as_wide_as_they_would_be_unless_cards_in_front_of_the_dealer_reach_further():
    zones = zones_for(RECORDED, (2540, 1510), DEALER, MINE)
    assert [(left, right) for left, _, right, _ in zones] == [(0.15, 0.85), (0.25, 0.75)]
    # A simulator in the left part of the chosen table: my cards are still below the dealer's.
    off = [card("2", 800, 614), card("9", 560, 874), card("A", 670, 874)]
    zones = zones_for(off, (2540, 1510), DEALER, MINE)
    assert whose(off, (2540, 1510), zones) == [("2", Zone.DEALER), ("9", Zone.PLAYER), ("A", Zone.PLAYER)]


def test_others_beside_me_are_not_taken_into_the_box_for_mine():
    mine = [card("9", 1152, 874), card("A", 1262, 874)]
    others = [card("4", 300, 860), card("J", 2150, 860)]
    cards = [card("2", 1154, 614), *mine, *others]
    zones = zones_for(cards, (2540, 1510), DEALER, MINE)
    assert whose(cards, (2540, 1510), zones) == [
        ("2", Zone.DEALER), ("9", Zone.PLAYER), ("A", Zone.PLAYER), ("4", Zone.OTHER), ("J", Zone.OTHER)
    ]  # fmt: skip


@pytest.mark.parametrize("seed", range(2_900_700, 2_900_724))
def test_offered_boxes_tell_the_dealers_cards_from_the_others_on_practice_tables(seed):
    """Tables with other colours, fonts and layouts, alone or with others. Where boxes are offered at all, the
    dealer's box holds the dealer's cards and no others: compared with the boxes that the table was made with."""
    scene = mock_scene(seed, seats=seed % 3, rules=Rules(), shoes=1, animated=False)
    width, height = scene.pixels
    truth = Calibration(Rect(0, 0, width, height), scene.timeline.dealer_zone, scene.timeline.player_zone)
    reader = CardReader(truth, load_rank_model())
    for t in random_moments(scene, 8, seed):
        cards = [c for c in reader.observe(scene.frame(t), t).cards if c.confidence >= 0.9]
        zones = zones_for(cards, (width, height), DEALER, MINE)
        if zones is None:
            continue
        said = [(label, zone is Zone.DEALER) for label, zone in whose(cards, (width, height), zones)]
        assert said == [(c.label, c.zone is Zone.DEALER) for c in cards], (seed, t)


def test_the_cards_on_a_picture_of_a_table_are_found_and_given_boxes():
    scene = mock_scene(2_900_709, seats=0, rules=Rules(), shoes=1, animated=False)
    size = scene.pixels
    t = next(random_moments(scene, 1, 2_900_709))
    cards, zones = look_at(scene.frame(t), DEALER, MINE)
    truth = (scene.timeline.dealer_zone, scene.timeline.player_zone)
    assert whose(cards, size, zones) == whose(cards, size, truth)
    assert {zone for _, zone in whose(cards, size, zones)} == {Zone.DEALER, Zone.PLAYER}


def test_a_picture_without_cards_gets_no_boxes():
    assert look_at(np.zeros((400, 600, 3), np.uint8), DEALER, MINE) == ([], None)


def lying(dealer: Zone, mine: Zone) -> list[DetectedCard]:
    """The recorded table, with these zones for the dealer's card and for mine."""
    return [replace(c, zone=dealer if c.label == "2" else mine) for c in RECORDED]


@pytest.mark.parametrize(
    "cards, had_mine, said",
    [
        (lying(Zone.DEALER, Zone.PLAYER), False, False),
        # What happened to the first user: my cards were counted as the dealer's.
        (lying(Zone.DEALER, Zone.DEALER), False, True),
        (lying(Zone.DEALER, Zone.DEALER), True, True),
        (lying(Zone.PLAYER, Zone.PLAYER), True, True),  # the dealer's card is taken for mine
        (lying(Zone.OTHER, Zone.PLAYER), True, True),
        (lying(Zone.DEALER, Zone.OTHER), False, True),  # my box misses my cards
        (lying(Zone.DEALER, Zone.OTHER), True, False),  # it has held them before: I sit this one out
        ([card("2", 1154, 614, zone=Zone.DEALER)], False, None),
        ([card("9", 1152, 874, zone=Zone.DEALER)], False, None),
        ([], False, None),
    ],
)
def test_cards_that_the_boxes_take_for_what_they_cannot_be(cards, had_mine, said):
    assert misplaced(cards, 2540, had_mine) is said


def test_hands_to_the_sides_are_not_taken_for_mine():
    others = [card("4", 300, 860, zone=Zone.OTHER), card("J", 2150, 860, zone=Zone.OTHER)]
    assert misplaced([card("2", 1154, 614, zone=Zone.DEALER), *others], 2540, had_mine=False) is None


def test_unsure_readings_are_not_gone_by():
    doubtful = replace(card("9", 1152, 874, zone=Zone.DEALER), confidence=0.5)
    assert misplaced([card("2", 1154, 614, zone=Zone.DEALER), doubtful], 2540, had_mine=False) is None


@pytest.mark.parametrize("seed", range(2_900_700, 2_900_724))
def test_the_boxes_of_a_practice_table_are_never_found_wrong(seed):
    scene = mock_scene(seed, seats=seed % 3, rules=Rules(), shoes=1, animated=False)
    width, height = scene.pixels
    truth = Calibration(Rect(0, 0, width, height), scene.timeline.dealer_zone, scene.timeline.player_zone)
    reader = CardReader(truth, load_rank_model())
    had_mine = False
    for t in random_moments(scene, 12, seed):
        cards = reader.observe(scene.frame(t), t).cards
        assert misplaced(cards, width, had_mine) is not True, (
            seed,
            t,
            [(c.label, c.zone.name) for c in cards],
        )
        had_mine = had_mine or any(c.zone is Zone.PLAYER for c in cards)

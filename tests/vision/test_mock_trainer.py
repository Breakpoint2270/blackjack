"""The made-up copy of blackjacktrainer.fyi: where its cards lie, and which of them lie on their side.

The numbers are those of the trainer's own page script (CSS pixels, desktop width).
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Action, Calibration, Rect, Rules, SurrenderRule, Zone
from blackjack_coach.vision.mock import game as g
from blackjack_coach.vision.mock import trainer
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.ranks import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser

RULES = Rules(decks=6, double_after_split=True)
SIZE = (1512, 806)


def spots(places):
    return [(round(x, 1), round(y, 1), side) for x, y, side in places]


def test_my_first_two_cards_stand_side_by_side_and_the_next_ones_move_together():
    [two] = trainer.my_hands([(2, None)], alone=False)
    assert spots(two) == [(-76, 0, False), (4, 0, False)]
    [three] = trainer.my_hands([(3, None)], alone=True)
    assert [x for x, _, _ in three] == [-76, -7, 62]  # 69 apart, a third of the way to 48
    [three] = trainer.my_hands([(3, None)], alone=False)
    assert [x for x, _, _ in three] == [-76, -8, 60]  # the other players leave the row only 208
    [five] = trainer.my_hands([(5, None)], alone=False)
    assert five[1][0] - five[0][0] == pytest.approx(34.0)


def test_the_card_of_a_double_lies_sideways_and_overlaps_the_card_before():
    [hand] = trainer.my_hands([(3, 2)], alone=False)
    assert [side for _, _, side in hand] == [False, False, True]
    assert hand[1][0] - hand[0][0] == 48
    x = hand[2][0]
    assert x - hand[1][0] >= 0.45 * 72 and x < hand[1][0] + 72  # over the card before, not over its index


def test_split_hands_stand_apart_and_each_has_its_own_fan():
    left, right = trainer.my_hands([(1, None), (2, None)], alone=False)
    assert right[1][0] - right[0][0] == 40  # 55 per cent of a card
    assert right[0][0] - left[0][0] == pytest.approx(226, abs=1)  # far more than side by side (80)


def test_split_aces_get_their_card_sideways():
    left, right = trainer.my_hands([(2, 1), (2, 1)], alone=False)
    assert [side for _, _, side in left] == [False, True]
    assert [side for _, _, side in right] == [False, True]


def test_the_ai_players_stand_left_and_right_of_me_and_overlap_their_cards():
    left, right = trainer.seats([2, 3], my_place=1, gap=250)
    assert [round(x) for x in right[1:]] == [round(right[0] + 24 * n) for n in (1, 2)]
    assert left[-1] + 56 < -125 and right[0] > 125  # outside my middle column
    longer_left, _ = trainer.seats([3, 3], my_place=1, gap=250)
    assert longer_left[0] < left[0] and longer_left[-1] == pytest.approx(left[-1])  # grows outwards


def test_the_seats_move_out_when_my_hands_need_room():
    assert trainer.seat_gap([(2, None)]) == 250
    assert trainer.seat_gap([(4, None)]) == 300
    assert trainer.seat_gap([(1, None), (2, None)]) == 360


def scene_of(seed, policy, seats=2, *, rules=RULES, decision_delay=0.5, **kwargs):
    look = themed_look("trainer", seed=seed, seats=seats)
    return mock_scene(
        seed,
        look=look,
        seats=seats,
        rules=rules,
        size=SIZE,
        policy=policy,
        decision_delay=decision_delay,
        **kwargs,
    )


def doubling(asked):
    return Action.DOUBLE if Action.DOUBLE in asked.options else g.basic_strategy(asked)


def splitting(asked):
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)


def moments(scene, seconds, step=0.5):
    t = 0.0
    while t < seconds and scene.timeline.finished_at is None:
        t += step
        scene.timeline.advance(t)
        yield t


def test_a_doubled_card_is_drawn_lying_on_its_side():
    scene = scene_of(3, doubling)
    for t in moments(scene, 60):
        lying = [c for c in scene.cards_at(t) if c.zone == "player" and c.face[2] > c.face[3] and c.resting]
        if lying:
            break
    else:
        pytest.fail("no doubled card in a minute")
    [card] = lying
    x, y, w, h = (round(v) for v in card.face)
    assert w == pytest.approx(h / (72 / 104), abs=2)
    assert x <= card.rank[0] and card.rank[0] + card.rank[2] <= x + w
    frame = scene.frame(t)
    upright = cv2.rotate(frame[y : y + h, x : x + w], cv2.ROTATE_90_CLOCKWISE)
    sprite = next(c for c in scene.timeline.cards if c.number == card.number)
    face = sprite.art.face(sprite.card).image
    drawn = np.frombuffer(face.constBits(), np.uint8).reshape(face.height(), face.bytesPerLine() // 4, 4)
    drawn = cv2.resize(drawn[:, : face.width(), :3], (upright.shape[1], upright.shape[0]))
    inner = (
        slice(upright.shape[0] // 12, -upright.shape[0] // 12),
        slice(upright.shape[1] // 12, -upright.shape[1] // 12),
    )
    assert np.abs(upright[inner].astype(int) - drawn[inner]).mean() < 12
    assert card.clear > 0.9


def test_split_hands_are_played_from_the_right_and_split_aces_lie_sideways():
    scene = scene_of(2, splitting, rounds=200)
    splits = ace_splits = 0
    filled: dict[
        tuple[int, int, int], float
    ] = {}  # (shoe, round, hand) -> when it was first seen with two cards
    for t in moments(scene, 900, step=0.2):
        mine = [c for c in scene.cards_at(t) if c.zone == "player" and c.resting and c.flat]
        if {c.hand for c in mine} != {0, 1}:
            continue
        key = (scene.timeline.shoe, scene.timeline.round)
        counts = [sum(c.hand == n for c in mine) for n in (0, 1)]
        for n in (0, 1):
            if counts[n] >= 2:
                filled.setdefault((*key, n), t)
        if (*key, 0) in filled and (*key, 1) in filled and filled.pop((*key, -1), None) is None:
            filled[(*key, -1)] = t
            splits += 1
            assert filled[(*key, 1)] < filled[(*key, 0)]  # the right hand gets its second card first
            if [c.label for c in mine].count("A") >= 2 and counts == [2, 2]:
                ace_splits += any(c.face[2] > c.face[3] for c in mine)
        if splits > 3 and ace_splits:
            break
    assert splits > 3
    assert ace_splits


def test_the_ai_players_cards_are_smaller_than_mine():
    scene = scene_of(5, g.basic_strategy, seats=3)
    for t in moments(scene, 30):
        cards = scene.cards_at(t)
        if {c.zone for c in cards} == {"dealer", "player", "other"}:
            break
    mine = [c.face[3] for c in cards if c.zone == "player" and c.face[3] > c.face[2]]
    theirs = [c.face[3] for c in cards if c.zone == "other"]
    assert max(theirs) == pytest.approx(80 / 104 * max(mine), rel=0.03)


def test_every_card_of_the_ai_players_can_be_read_before_the_next_one_covers_part_of_it():
    scene = scene_of(8, g.basic_strategy, seats=3, rounds=30)
    clear: dict[tuple[int, int, int], float] = {}
    for t in moments(scene, 400, step=0.2):
        for card in scene.cards_at(t):
            if card.zone == "other" and card.resting and card.flat:
                key = (scene.timeline.shoe, card.round, card.number)
                clear[key] = max(clear.get(key, 0.0), card.clear)
    assert len(clear) > 100
    assert min(clear.values()) > 0.99


def reader_of(scene):
    line = scene.timeline
    calibration = Calibration(Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone)
    return Recogniser(calibration, load_rank_model())


def overlap(a: Rect, b: tuple[float, float, float, float]) -> float:
    x, y, w, h = b
    wide = min(a.right, x + w) - max(a.x, x)
    high = min(a.bottom, y + h) - max(a.y, y)
    return max(0.0, wide) * max(0.0, high) / (a.w * a.h)


@pytest.mark.parametrize("seed", [3, 6, 9])
def test_cards_that_lie_on_their_side_are_read(seed):
    scene = scene_of(seed, doubling)
    reader = reader_of(scene)
    read = []
    for t in moments(scene, 200):
        lying = [
            c
            for c in scene.cards_at(t)
            if c.zone == "player" and c.face[2] > c.face[3] and c.resting and c.flat and c.clear > 0.95
        ]
        if not lying:
            continue
        seen = reader.observe(scene.frame(t), t).cards
        for card in lying:
            found = [d for d in seen if overlap(d.box, card.rank) > 0.5]
            assert [(d.label, d.zone, d.turned) for d in found] == [(card.label, Zone.PLAYER, True)]
            assert found[0].rank_height == pytest.approx(card.rank[2], abs=3)
            read.append(card.number)
        if len(set(read)) >= 3:
            break
    assert len(set(read)) >= 3


@pytest.mark.parametrize(
    ("seed", "policy", "zoom"),
    [(3, doubling, 1), (6, doubling, 1), (66, g.basic_strategy, 1), (66, g.basic_strategy, 0.5)],
)
def test_a_card_on_its_side_is_read_wherever_my_box_ends(seed, policy, zoom):
    """Most of it can lie outside of my box. And the other card can seem to go on under it: an ace that was split does."""
    scene = scene_of(seed, policy, seats=1, times=zoom)
    line, (width, height) = scene.timeline, scene.pixels
    read = {}
    for t in moments(scene, 100):
        cards = scene.cards_at(t)
        lying = [c for c in cards if c.zone == "player" and c.face[2] > c.face[3] and c.number not in read]
        if not lying or lying[0].clear < 0.95 or not all(c.resting and c.flat for c in cards):
            continue
        frame, card = scene.frame(t), lying[0]
        x, y, w, h = card.rank
        left, top, right, bottom = line.player_zone
        ends = [  # a little beyond the middle of the rank
            (left, top, (x + 0.55 * w) / width, bottom),
            (left, top, right, (y + 0.55 * h) / height),
            ((x + 0.45 * w) / width, top, right, bottom),
            (left, (y + 0.45 * h) / height, right, bottom),
        ]
        for zone in ends:
            reader = Recogniser(
                Calibration(Rect(0, 0, width, height), line.dealer_zone, zone), load_rank_model()
            )
            found = [d for d in reader.observe(frame, t).cards if overlap(d.box, card.rank) > 0.5]
            assert [(d.label, d.zone, d.turned) for d in found] == [(card.label, Zone.PLAYER, True)], (
                t,
                zone,
            )
        read[card.number] = t
        if len(read) >= 2:
            break
    assert len(read) >= 2


@pytest.mark.parametrize("light", [1.0, 0.75, 0.51])
def test_a_rank_ends_where_blank_paper_goes_right_across(light):
    """The next card throws its shadow on the right edge of a 7 and of the suit below it. When a dialog darkened the
    page, that joined the two. Then the 7 looked as high as one of mine, and it was counted once more."""
    scene = scene_of(22, g.basic_strategy, seats=3)
    sevens = 0
    for t in moments(scene, 45, step=1.5):
        if t > 34:
            frame = (scene.frame(t) * light + 0.5).astype(np.uint8)
            seen = reader_of(scene).observe(frame, t).cards
            for card in scene.cards_at(t):
                if card.zone is Zone.OTHER and card.resting and card.flat and card.clear > 0.9:
                    x, y, _, high = card.rank
                    near = [
                        c for c in seen if abs(c.box.x - x) < 0.2 * high and abs(c.box.y - y) < 0.2 * high
                    ]
                    assert [c.label for c in near] == [card.label]
                    assert near[0].box.h == pytest.approx(high, rel=0.15)
                    sevens += card.label == "7" and card.clear < 1
    assert sevens > 5


def test_a_card_whose_margin_lies_under_another_players_card_is_read_as_what_it_is():
    """Four split hands need so much room that the left one lies partly under the cards of the player beside me. The
    left part of its 9 looks like a Q. That reading was thrown out, and the whole 9 was found, but called a Q."""
    rules = replace(
        RULES, hit_soft_17=True, surrender=SurrenderRule.LATE, penetration=0.75, max_split_hands=4
    )
    scene = scene_of(71000, g.basic_strategy, seats=3, rules=rules, decision_delay=1.0)
    reader = reader_of(scene)
    for t in (3.0, 27.8):
        scene.timeline.advance(t)
        seen = reader.observe(scene.frame(t), t).cards
    mine = [card for card in scene.cards_at(t) if card.zone is Zone.PLAYER and card.resting]
    assert sorted(card.label for card in mine) == ["10", "3", "9", "9", "9", "9"]
    for card in mine:
        assert [c.label for c in seen if overlap(c.box, card.rank) > 0.5] == [card.label], card.rank


def test_upright_cards_are_never_taken_for_cards_on_their_side():
    scene = scene_of(4, g.basic_strategy, seats=3, rounds=30)
    reader = reader_of(scene)
    checked = 0
    for t in moments(scene, 150):
        frame = scene.frame(t)
        lying = [c for c in scene.cards_at(t) if c.face[2] > c.face[3]]
        for card in reader.observe(frame, t).cards:
            if card.turned:
                assert any(overlap(card.box, c.rank) > 0.5 for c in lying), (t, card.label, card.box)
        checked += 1
    assert checked > 100

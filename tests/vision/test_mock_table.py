"""The mock table: its looks, its buttons, and the program with its window and its truth file.

The rules of its game are tested in ``test_mock_game``, a grab from a real screen in ``test_live_window``.
"""

import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from blackjack_coach.interfaces import Action, Rules
from blackjack_coach.vision import mock_table
from blackjack_coach.vision.mock.drawn import drawn_ranks
from blackjack_coach.vision.mock.looks import THEMES, random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.qt import ensure_qt


def shown(scene, t: float) -> np.ndarray:
    scene.timeline.advance(t)
    return scene.frame(t)


# -- Looks. --


def test_a_look_can_be_asked_for_before_anything_else_has_started_qt():
    """Asking Qt for its fonts too early ends the whole program, without an exception."""
    code = "from blackjack_coach.vision.mock.looks import random_look, themed_look; themed_look('modern', seed=1)"
    environment = {name: value for name, value in os.environ.items() if name != "QT_QPA_PLATFORM"}
    assert subprocess.run([sys.executable, "-c", code], env=environment, timeout=60).returncode == 0


def test_every_theme_shows_the_same_game_in_another_look():
    pictures, ranks = {}, set()
    for name in THEMES:
        ensure_qt()
        scene = mock_scene(4, look=themed_look(name, seed=4), size=(900, 640))
        pictures[name] = shown(scene, 5.0)
        assert scene.look.name == name
        ranks.add(tuple(sorted((c.label, c.suit) for c in scene.cards_at(5.0) if c.zone == "player")[:2]))
    assert len(ranks) == 1
    for a in THEMES:
        for b in THEMES:
            assert a == b or np.abs(pictures[a].astype(int) - pictures[b]).mean() > 5


def test_a_seed_decides_everything():
    first, again, other = (mock_scene(seed, seats=2) for seed in (11, 11, 12))
    for t in (0.0, 3.0, 9.0):
        picture = shown(first, t)
        assert np.array_equal(picture, shown(again, t))
        assert not np.array_equal(picture, shown(other, t))


def test_on_a_high_resolution_screen_the_same_table_is_larger():
    usual, large = (mock_scene(1_940_012, seats=1, times=times) for times in (1, 3))
    small, big = shown(usual, 8.0), shown(large, 8.0)
    assert big.shape == (2160, 3300, 3) and len(large.cards_at(8.0)) >= 3
    assert np.abs(cv2.resize(big, (1100, 720), interpolation=cv2.INTER_AREA) - small.astype(float)).mean() < 3
    for a, b in zip(usual.cards_at(8.0), large.cards_at(8.0), strict=True):
        assert a.label == b.label
        assert b.rank[2:] == pytest.approx([3 * side for side in a.rank[2:]], rel=0.1)


def test_random_looks_differ_in_what_matters():
    ensure_qt()
    looks = [random_look(seed, seats=seed % 4, max_hands=2) for seed in range(60)]
    for part in ("font", "ten", "suit_place", "face", "back", "four_corners", "border"):
        assert len({getattr(look.card, part) for look in looks}) >= 2, part
    for part in ("arrival", "clear", "deal_at_once", "pointer", "shuffle_before_clearing"):
        assert len({getattr(look.motion, part) for look in looks}) >= 2, part
    assert len({look.my_fan.kind for look in looks}) >= 3
    assert min(look.card.height for look in looks) < 90 < 150 < max(look.card.height for look in looks)
    assert len({len(set(look.card.colours)) for look in looks}) >= 2  # two- and four-colour decks


def test_what_is_held_out_never_turns_up_by_itself():
    ensure_qt()
    usual = [random_look(seed, seats=seed % 4, max_hands=2) for seed in range(80)]
    strange = [random_look(seed, seats=0, max_hands=2, held_out=("font", "layout")) for seed in range(20)]
    assert not {look.card.font for look in usual} & {look.card.font for look in strange}
    assert "rows" not in {look.my_fan.kind for look in usual}
    assert "sideways" not in {look.board.name for look in usual}
    assert all(look.my_fan.kind == "rows" or look.board.name == "sideways" for look in strange)
    # Some of the usual looks have ranks from no font at all. An unknown font must be a font.
    assert 5 <= sum(look.card.drawn is not None for look in usual) <= 30
    assert all(look.card.drawn is None for look in strange)


def test_crowded_print():
    """One deck in five prints the index in the very corner of the card. Nothing else depends on that."""
    ensure_qt()
    usual, plain, crowded = (
        [random_look(seed, seats=seed % 4, crowded=choice) for seed in range(200)]
        for choice in (None, False, True)
    )
    assert 25 <= sum(look.card.crowded for look in usual) <= 55
    for by_seed, roomy, tight in zip(usual, plain, crowded, strict=True):
        assert by_seed == (tight if by_seed.card.crowded else roomy)
        assert tight.card.crowded and not roomy.card.crowded
        assert replace(tight, card=roomy.card) == roomy
    for choice in (False, True):
        scene = mock_scene(3, seats=3, crowded=choice)
        scene.timeline.advance(6.0)
        margins = {(c.rank[0] - c.face[0]) / c.face[3] for c in scene.cards_at(6.0)}
        assert margins and (max(margins) < 0.06) == choice


def test_made_up_alphabets():
    ensure_qt()
    shapes = set()
    for seed in range(30):
        ranks = drawn_ranks(seed)
        assert set(ranks) == {"A", *"23456789", "10", "T", *"JQK"}
        for text, path in ranks.items():
            box = path.boundingRect()
            assert abs(box.left()) < 0.01 and 0.15 < box.width() < 1.4, (seed, text)
            assert abs(box.top() + 1) < 0.01, (seed, text)  # as high as a capital letter
            assert abs(box.bottom()) < 0.01 or (text == "Q" and 0 < box.bottom() < 0.4), (seed, text)
        shapes.add(round(ranks["3"].boundingRect().width(), 3))
    assert len(shapes) > 25
    assert drawn_ranks(7)["4"] == drawn_ranks.__wrapped__(7)["4"] != drawn_ranks(8)["4"]


# -- A human player. --


class Player:
    """Presses the buttons of an interactive table."""

    def __init__(self, seed: int) -> None:
        ensure_qt()
        self.line = mock_scene(seed, look=themed_look("classic", seed=seed), interactive=True).timeline
        self.t = 0.0
        self.facts: list[dict] = []

    def wait(self, seconds: float = 6.0) -> None:
        for _ in range(round(seconds / 0.05)):
            self.t += 0.05
            self.line.advance(self.t)
            self.facts += [fact.data for fact in self.line.truth(self.t)]

    def ready(self) -> set[str]:
        return {text for text, _, ready in self.line.choices() if ready}

    def press(self, text: str) -> None:
        x, y, w, h = next(box for name, box, _ in self.line.choices() if name == text)
        self.line.press(x + w / 2, y + h / 2, self.t)
        self.wait()

    def count(self, kind: str) -> int:
        return sum(fact["type"] == kind for fact in self.facts)


def test_nothing_happens_before_somebody_presses_deal():
    player = Player(3)
    player.wait(3)
    assert player.facts == [] and player.ready() == {"Deal"}
    player.line.press(5, 5, player.t)  # beside the buttons
    player.press("Stand")  # not possible yet
    assert player.facts == []
    player.press("Deal")
    assert player.count("card") >= 3 and player.count("hole") == 1


def test_the_buttons_play_the_hand():
    moves = Counter()
    for seed in range(3, 30):
        player = Player(seed)
        player.press("Deal")
        for wish in ("Split", "Double", "Hit", "Hit", "Stand", "Stand"):
            if wish in player.ready():
                cards = player.count("card")
                player.press(wish)
                assert player.count("card") >= cards + (wish != "Stand")
                moves[wish] += 1
        player.wait()
        assert player.count("round_end") == 1 and player.ready() == {"Deal"}
        taken = [Action(f["action"]) for f in player.facts if f["type"] == "decision"]
        assert set(taken) <= {Action.SPLIT, Action.DOUBLE, Action.HIT, Action.STAND}
        if set(moves) == {"Split", "Double", "Hit", "Stand"}:
            return
    pytest.fail(f"some buttons were never of use: {moves}")


# -- Options. --


def test_the_defaults_of_the_program():
    options = mock_table._options([])
    assert (options.decks, options.penetration, options.penetration_jitter) == (8, 0.5, 0.05)
    assert (options.shoes, options.rounds, options.speed, options.autoplay) == (0, 0, 1.0, True)
    assert (options.size, options.pos, options.truth) == ((1100, 720), None, None)
    assert mock_table._options(["--no-autoplay"]).autoplay is False
    assert mock_table._options(["--pos", "40,30", "--size", "900,640"]).pos == (40, 30)


@pytest.mark.parametrize(
    "wrong",
    [["--speed", "0"], ["--size", "100,100"], ["--pos", "4"], ["--seats", "7"], ["--theme", "none"],
     ["--decision-delay", "-1"], ["--start-after", "-1"], ["--times", "0.5"]],
    ids=" ".join,
)  # fmt: skip
def test_options_that_make_no_sense_are_refused(wrong, capsys):
    with pytest.raises(SystemExit) as stop:
        mock_table._options(wrong)
    assert stop.value.code == 2
    assert "error" in capsys.readouterr().err


# -- The program and its truth file. --

KEYS = {
    "window": {"x", "y", "w", "h", "dealer_zone", "player_zone"},
    "card": {"seq", "label", "suit", "zone", "hand", "shoe", "round"},
    "hole": {"shoe", "round"},
    "split": {"shoe", "round"},
    "decision": {"hand", "cards", "dealer", "action", "shoe", "round"},
    "round_end": {"shoe", "round", "units", "doubled", "turned"},
    "shuffle": {"shoe"},
    "exit": set(),
}


def run(path, *options: str) -> list[dict]:
    """The program as a user would start it, only without a screen."""
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen"}
    command = [sys.executable, "-m", "blackjack_coach.vision.mock_table", "--truth", str(path), *options]
    before = time.monotonic()
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    facts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    times = [fact.pop("mono") for fact in facts]
    assert times == sorted(times) and before < times[0] and times[-1] < time.monotonic()
    return facts


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    """Two short shoes at high speed."""
    path = tmp_path_factory.mktemp("mock table") / "truth.jsonl"
    return run(
        path, "--seed", "21", "--theme", "modern", "--seats", "1", "--size", "900,640", "--shoes", "2",
        "--penetration", "0.1", "--penetration-jitter", "0", "--speed", "16", "--decision-delay", "0.02",
    )  # fmt: skip


def test_the_truth_file_has_the_format_of_the_spec(facts):
    for fact in facts:
        extra = {"theme", "seed", "seats", "decks"} if fact["type"] == "window" else set()
        assert set(fact) == {"type"} | KEYS[fact["type"]] | extra
    assert facts[0]["type"] == "window" and facts[-1] == {"type": "exit"}
    for end in (f for f in facts if f["type"] == "round_end"):
        hands = len(end["units"])
        assert hands >= 1 and len(end["doubled"]) == len(end["turned"]) == hands
        assert all(isinstance(flag, bool) for flag in end["doubled"] + end["turned"])
        # A hand wins or loses one bet, one and a half for a blackjack or half of one, and twice that when doubled.
        assert all(
            abs(u) in ((0, 2) if d else (0, 0.5, 1, 1.5))
            for u, d in zip(end["units"], end["doubled"], strict=True)
        )
    window = facts[0]
    assert (window["w"], window["h"]) == (900, 640)
    for zone in (window["dealer_zone"], window["player_zone"]):
        left, top, right, bottom = zone
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
    kinds = Counter(fact["type"] for fact in facts)
    assert kinds["window"] == kinds["exit"] == 1 and kinds["card"] > 60 and kinds["decision"] > 5


def test_the_truth_tells_a_possible_game(facts):
    cards = [f for f in facts if f["type"] == "card"]
    assert sorted(f["seq"] for f in cards) == sorted({f["seq"] for f in cards})
    assert {f["zone"] for f in cards} == {"player", "dealer", "other"}
    assert {f["suit"] for f in cards} == set("shdc")
    rounds = [f["round"] for f in facts if f["type"] == "round_end"]
    assert rounds == list(range(1, len(rounds) + 1))
    assert [f["shoe"] for f in facts if f["type"] == "shuffle"] == [1, 2]
    assert {f["shoe"] for f in cards} == {1, 2}
    for n in rounds:
        mine = [f for f in facts if f.get("round") == n]
        dealer = [f for f in mine if f["type"] == "card" and f["zone"] == "dealer"]
        holes = sum(f["type"] == "hole" for f in mine)
        assert holes == 1 and len(dealer) >= 1
        first = next((f for f in mine if f["type"] == "decision"), None)
        if first is not None:
            before = mine[: mine.index(first)]
            assert first["dealer"] == dealer[0]["label"]
            assert Counter(first["cards"]) == Counter(
                f["label"] for f in before if f["type"] == "card" and f["zone"] == "player"
            )


def test_the_window_shows_the_same_game_as_the_virtual_clock(facts):
    rules = Rules(penetration=0.1)
    look = themed_look("modern", seed=21, seats=1)
    scene = mock_scene(
        21, seats=1, size=(900, 640), rules=rules, look=look, shoes=2, penetration_jitter=0.0, speed=16
    )
    expected, t = [], 0.0
    while scene.timeline.finished_at is None:
        t += 0.05
        scene.timeline.advance(t)
        expected += [fact.data for fact in scene.timeline.truth(t)]

    def order(items):
        return [(f["type"], f["round"], f.get("label"), f.get("zone")) for f in items if "round" in f]

    assert order(facts) == order(expected)


def test_the_window_can_be_as_large_as_on_a_high_resolution_screen(tmp_path):
    usual, large = (
        run(tmp_path / f"{times}.jsonl", "--rounds", "1", "--speed", "16", "--decision-delay", "0", "--times", times)
        for times in ("1", "2.5")
    )  # fmt: skip
    assert (usual[0]["w"], usual[0]["h"]) == (1100, 720)
    assert (large[0]["w"], large[0]["h"]) == (2750, 1800)
    assert usual[1:] == large[1:]


def test_it_stops_after_the_given_number_of_rounds(tmp_path):
    options = ("--rounds", "2", "--speed", "20", "--decision-delay", "0", "--theme", "random", "--seed", "5")
    facts = run(tmp_path / "truth.jsonl", *options)
    assert [f["round"] for f in facts if f["type"] == "round_end"] == [1, 2]


def test_it_waits_with_the_first_card_and_notes_what_it_receives(tmp_path):
    """The place of the table is known at once, so that it can be chosen while it is still empty."""
    ensure_qt()
    path = tmp_path / "truth.jsonl"
    scene = mock_scene(3, rounds=1, speed=16, look=themed_look("classic", seed=3), decision_delay=0.0)
    window = mock_table.TableWindow(scene, mock_table.TruthFile(path), start_after=0.5)
    window.show()
    deadline = time.monotonic() + 20
    while window.isVisible():
        QTest.qWait(10)
        assert time.monotonic() < deadline
        if path.read_text().count("\n") == 1:  # only the place
            QTest.mouseClick(window, Qt.MouseButton.LeftButton)
            QTest.keyClick(window, Qt.Key.Key_A)
    facts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    place, first = facts[0], next(f for f in facts if f["type"] == "card")
    assert place["type"] == "window" and first["mono"] - place["mono"] >= 0.5
    received = [f["what"] for f in facts if f["type"] == "input"]
    assert received[:2] == ["MouseButtonPress", "KeyPress"]
    assert facts[-1]["type"] == "exit"


def test_impossible_rules_are_explained(capsys):
    ensure_qt()
    assert mock_table.main(["--penetration", "3"]) == 2
    assert "penetration" in capsys.readouterr().err

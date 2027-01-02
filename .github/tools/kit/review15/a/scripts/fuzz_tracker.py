"""Whole games for the tracker alone (no pixels): whose card, which hand, which round, as the mock table knows it.

python fuzz_tracker.py FIRST NUMBER [--look trainer|random] [--split] [--tired X] [--fps F] [--stop S] [--still] [--rounds R] [--notes N]
"""
import argparse, random, re, sys, time
from collections import Counter
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Action, Rules
from blackjack_coach.vision.mock import game as g
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.referee import Referee, Score
from blackjack_coach.vision.tracker import Tracker
sys.path.insert(0, ".")
from tests.vision.eyes import Eyes, TiredEyes

RULES = Rules(decks=6, double_after_split=True, max_split_hands=4)
KINDS = ("missed", "doubled", "phantoms", "misread", "wrong_zone", "wrong_hand", "rounds_joined", "rounds_torn")


sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import flights


def splitting(asked):
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)


def play(seed, o):
    rng = random.Random(f"fuzz {seed}")
    seats = seed % 4 if o.seats is None else o.seats
    look = themed_look(o.look, seed=seed, seats=seats) if o.look != "random" else None
    size = (1512, 806) if o.look == "trainer" else (1100, 720)
    how = flights.look_for(o, seed, seats, {} if look is None else {"look": look})
    scene = mock_scene(seed, seats=seats, size=size, rules=RULES, rounds=o.rounds, animated=not o.still,
                       policy=splitting if o.split else g.basic_strategy, decision_delay=o.delay, speed=o.speed, **how)
    line = scene.timeline
    flights.change(scene, o)
    tracker, referee = Tracker(VisionConfig(fps=o.fps)), Referee()
    eyes = TiredEyes(seed, size, trouble=o.tired) if o.tired else Eyes()
    t = shown = stands = 0.0
    stopped = set()
    while line.finished_at is None or shown < line.finished_at + 1.5:
        t += 1 / o.fps
        if t >= stands:
            shown += 1 / o.fps
            line.advance(shown)
            if o.stop:
                for c in scene.cards_at(shown):
                    if not c.resting and c.number not in stopped and rng.random() < 0.3:
                        stopped.add(c.number)
                        stands = t + o.stop
                        break
        if o.skip and random.Random(f"skip {seed} {round(t * o.fps)}").random() < o.skip:
            continue  # the app was still busy with the last picture
        truth, cards = line.truth(shown), scene.cards_at(shown)
        seen = eyes.look(t, cards)
        events = tracker.update(seen, eyes.still_there, None, eyes.alike) if seen else []
        referee.watch(t, truth, cards, events, tracker.places)
    score = referee.score()
    hopeless = [n for n in referee.unreported() if o.tired and eyes.best_view[n] < 3]
    score.missed -= len(hopeless)
    return score, {k: getattr(score, k) for k in KINDS if getattr(score, k)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int); p.add_argument("number", type=int)
    p.add_argument("--look", default="trainer"); p.add_argument("--split", action="store_true")
    p.add_argument("--tired", type=float, default=0); p.add_argument("--fps", type=float, default=15)
    p.add_argument("--stop", type=float, default=0); p.add_argument("--still", action="store_true")
    p.add_argument("--rounds", type=int, default=12); p.add_argument("--notes", type=int, default=3)
    p.add_argument("--seats", type=int); p.add_argument("--delay", type=float, default=0.6); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=50)
    p.add_argument("--skip", type=float, default=0.0)
    flights.options(p)
    o = p.parse_args()
    begin, total, wrong, whose = time.time(), Score(), Counter(), Counter()
    n = 0
    for seed in range(o.first, o.first + o.number):
        if time.time() - begin > o.seconds:
            break
        n += 1
        score, bad = play(seed, o)
        total += score
        for note in score.notes:
            if note.endswith("missed"):
                whose[re.search(r"card \d+, (\w+, [\w ]+)\)", note).group(1)] += 1
        if bad:
            wrong["games"] += 1
            if o.notes:
                print(seed, bad, "|", *score.notes[:o.notes], sep="  ")
    print(f"{' '.join(sys.argv[1:])}: {n} games, {total.dealt} cards, {total.rounds} rounds (found {total.rounds_found}), {total.splits} splits, "
          f"{wrong['games']} games not right:", {k: getattr(total, k) for k in KINDS if getattr(total, k)}, "missed:", dict(whose), f"{time.time() - begin:.0f} s")

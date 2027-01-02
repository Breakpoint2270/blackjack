"""many_hands.py FIRST COUNT SEATS(-1: 0 to 3 in turn) ANIMATED(1/0) LOOK PROCESSES [FPS]
Rounds in which every pair is split, from a stacked shoe, for the tracker alone with perfect readings: how many go wrong, by the number of my hands."""
import random, sys, time
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Action, Rules, hand_total
from blackjack_coach.vision.mock import game as g
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.referee import Referee
from blackjack_coach.vision.tracker import Tracker
import os
sys.path.insert(0, os.environ.get("TREE", "."))
from tests.vision.eyes import Eyes

KINDS = ("missed", "doubled", "phantoms", "misread", "wrong_zone", "wrong_hand", "rounds_joined", "rounds_torn")
PLAIN = g.Game._new_shoe

def splitting(asked):
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)

def play(job):
    seed, seats, animated, look, fps = job
    rng = random.Random(f"many {seed}")
    ranks = rng.sample("A 2 3 4 5 6 7 8 9 10 J Q K".split(), 3)
    def stacked(self):
        PLAIN(self)
        mix = random.Random(f"shoe {seed}")
        for n, card in enumerate(self._shoe):
            if mix.random() < 0.6:
                self._shoe[n] = replace(card, label=mix.choice(ranks))
    g.Game._new_shoe = stacked
    seats = seed % 4 if seats < 0 else seats
    size = (1512, 806) if look == "trainer" else (1100, 720)
    how = {} if look == "random" else {"look": themed_look(look, seed=seed, seats=seats)}
    scene = mock_scene(seed, seats=seats, size=size, rules=Rules(decks=6, double_after_split=True, max_split_hands=4), rounds=3,
                       animated=animated, policy=splitting, decision_delay=0.6, **how)
    line, tracker, referee, eyes = scene.timeline, Tracker(VisionConfig(fps=fps)), Referee(), Eyes()
    t, hands, most = 0.0, 0, {}
    while line.finished_at is None or t < line.finished_at + 1.5:
        t += 1 / fps
        line.advance(t)
        truth, cards = line.truth(t), scene.cards_at(t)
        mine = {c.hand for c in cards if str(c.zone) == "player"}
        seen = eyes.look(t, cards)
        events = tracker.update(seen, eyes.still_there, None, eyes.alike) if seen else []
        referee.watch(t, truth, cards, events, tracker.places)
        hands = max(hands, len(mine))
    score = referee.score()
    return seed, hands, {k: getattr(score, k) for k in KINDS if getattr(score, k)}, score.dealt, score.rounds, score.notes[:2]

if __name__ == "__main__":
    first, count, seats, animated, look, processes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5], int(sys.argv[6])
    fps = float(sys.argv[7]) if len(sys.argv) > 7 else 15
    begin, games, wrong, kinds, dealt = time.time(), Counter(), Counter(), {}, Counter()
    with Pool(processes) as pool:
        for seed, hands, bad, cards, rounds, notes in pool.imap_unordered(play, [(s, seats, animated, look, fps) for s in range(first, first + count)]):
            games[hands] += 1; dealt[hands] += cards
            if bad:
                wrong[hands] += 1; kinds.setdefault(hands, Counter()).update(bad)
                print(seed, hands, bad, *notes, sep="  ")
    for hands in sorted(games):
        print(f"most hands {hands}: {games[hands]} games of 3 rounds, {dealt[hands]} cards, {wrong[hands]} games wrong {dict(kinds.get(hands, {}))}")
    print(f"{' '.join(sys.argv[1:])}: {time.time() - begin:.0f} s")

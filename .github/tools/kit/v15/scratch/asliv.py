"""A made-up game watched as the app does it: a picture 15 times a second, and only the newest one is read once the
reading of the last one has ended. asliv.py SEED SEATS WIDTHxHEIGHT ROUNDS FACTOR THEME [SLOW_ABOVE_MS]
FACTOR: how much slower than this computer the other one is. 0 = every picture is read, -3 = every third one."""
import sys, time, math, pickle
from collections import Counter
import cv2, numpy as np
cv2.setNumThreads(1)
from blackjack_coach.config import *
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.looks import themed_look
def play(seed, seats, size, rounds, factor, theme="trainer", slow=1e9, save=None, rules=None):
    rules = rules or mc.Table(seed, mc.KINDS[0], rounds, trainers=theme == "trainer").rules
    scene = mock_scene(seed, seats=seats, size=size, rules=rules, look=themed_look(theme, seed=seed, seats=seats) if theme != "random" else None, rounds=rounds, decision_delay=1.0)
    line = scene.timeline
    watcher = mc.TableWatcher(mc.Calibration(mc.Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone), mc.VisionConfig())
    session = mc.GameSession(rules, manual=False)
    dealt, took, kept = {}, [], []
    n = 0  # number of the picture
    known = 0
    while line.finished_at is None or n / 15 < line.finished_at + 2.0:
        t = n / 15
        while known <= n:  # what lies there in the pictures that are skipped, too
            line.advance(known / 15)
            for card in scene.cards_at(known / 15):
                if card.flat and card.resting and card.number not in dealt: dealt[card.number] = (mc.LABEL_TO_VALUE[card.label], card.label, card.zone.value, card.round, round(known / 15, 2))
            known += 1
        frame = scene.frame(t)
        longest = Counter()
        for card in scene.cards_at(t):
            longest[(card.zone, getattr(card, "owner", 0), getattr(card, "hand", 0))] += 1
        a = time.thread_time(); events = watcher.process(frame, t); d = time.thread_time() - a
        for e in events: session.handle(e)
        took.append((t, d, max((v for k, v in longest.items()), default=0)))
        if d * 1000 > slow and save is not None: save.append((t, d, frame.copy()))
        n = n - int(factor) if factor < 0 else max(n + 1, math.floor((t + factor * d) * 15 + 1e-6)) if factor else n + 1
    want, got = Counter(v[0] for v in dealt.values()), mc._counted(session, rules)
    return dealt, want, got, took
if __name__ == "__main__":
    seed, seats, size, rounds, factor, theme = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    dealt, want, got, took = play(seed, seats, size, rounds, factor, theme)
    d = np.array([x[1] for x in took]) * 1000
    print(f"{seed} seats {seats} {size} factor {factor}: {len(dealt)} cards, missed {dict(want - got)}, too many {dict(got - want)}; {len(d)} pictures: median {np.median(d):.0f} ms, 90% {np.percentile(d, 90):.0f}, 99% {np.percentile(d, 99):.0f}, longest {d.max():.0f}; above 100 ms: {(d > 100).sum()}")

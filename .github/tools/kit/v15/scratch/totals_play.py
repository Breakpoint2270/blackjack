"""Plays rounds at practice tables that print totals, with a recogniser that takes each 3 for a 5."""
import sys, time, collections
from dataclasses import replace
import cv2, numpy as np
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import *
from blackjack_coach.vision.evaluate import calibration_of
from blackjack_coach.vision.mock.play import mock_scene, workers
from blackjack_coach.vision.mock.referee import Referee
from blackjack_coach.vision.ranks import load_rank_model, LABELS
from blackjack_coach.vision.watcher import TableWatcher
import blackjack_coach.vision.numbers as numbers
from blackjack_coach.vision import printed

class Confused:
    labels = LABELS
    def __init__(self, sure):
        self.model, self.sure = load_rank_model(), sure
    def predict_proba(self, patches):
        chances = self.model.predict_proba(patches).copy()
        if self.sure:
            three, five = LABELS.index("3"), LABELS.index("5")
            either = chances[:, three] + chances[:, five]
            is3 = chances[:, three] > chances[:, five]
            sure = np.where(is3, self.sure, 0.98)
            chances[:, three], chances[:, five] = (1 - sure) * either, sure * either
        return chances

def play(job):
    seed, seats, rounds, sure, animated = job
    cv2.setNumThreads(1)
    scene = mock_scene(seed, seats=seats, rules=Rules(), shoes=1, rounds=rounds, animated=animated)
    line = scene.timeline
    style = (scene.look.table.badge, scene.look.table.badge_place, line._badge_style)
    watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=15), Confused(sure))
    spent = []
    read = watcher._totals._read
    def timed(picture):
        t = time.perf_counter(); out = read(picture); spent.append((time.perf_counter() - t, picture.shape, [n.text for n in out])); return out
    watcher._totals._read = timed
    withs, without = Referee(), Referee()
    number, frame, last = 0, None, 0.0
    said, fixes, seconds = [], [], []
    while line.finished_at is None or last <= line.finished_at + 2:
        t = number / 15
        line.advance(t)
        if frame is None or line.moved(last, t):
            frame = scene.frame(t)
        start = time.perf_counter()
        events = watcher.process(frame, t)
        seconds.append(time.perf_counter() - start)
        cards, truth = scene.cards_at(t), list(line.truth(t))
        said += [(t, e) for e in events if isinstance(e, HandTotal)]
        fixes += [(t, e) for e in events if isinstance(e, CardRelabelled) and e.total]
        withs.watch(t, truth, cards, events, watcher.places)
        without.watch(t, truth, cards, [e for e in events if not (isinstance(e, CardRelabelled) and e.total)], watcher.places)
        number, last = number + 1, t
    a, b = withs.score(), without.score()
    spots = {str(z): [(s.from_top, round(s.offset, 2), round(s.size, 2), s.hits, len(s.votes)) for s in spots if s.trusted] for z, spots in watcher._totals._spots.items()}
    ms = sorted(1000 * s for s, *_ in spent) or [0]
    return (job, style, a, b, len(said), len(fixes), spots, len(spent), ms[len(ms)//2], ms[-1], number, 1000 * sum(seconds) / len(seconds), 1000 * sorted(seconds)[int(.99 * len(seconds))])

if __name__ == "__main__":
    rounds, sure, first, count = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    jobs = [(first + n, n % 4, rounds, sure, n % 3 != 1) for n in range(count)]
    total = collections.Counter()
    with workers(2) as pool:
        for job, style, a, b, said, fixes, spots, looks, mid, longest, number, mean, p99 in pool.imap(play, jobs):
            print(f"seed {job[0]} seats {job[1]} {'/'.join(map(str, style))}: dealt {a.dealt}, missed {a.missed}, twice {a.doubled}, misread without {b.misread} with {a.misread} (asked {a.misread_and_asked}); "
                  f"said {said}, fixed {fixes}; reads {looks}: {mid:.0f} ms, longest {longest:.0f}; pictures {number}: {mean:.1f} ms, 99% {p99:.0f} ms")
            print("     ", spots, flush=True)
            for note in a.notes[:6]: print("        ", note)
            total.update(dealt=a.dealt, missed=a.missed, twice=a.doubled, without=b.misread, misread=a.misread, said=said, fixed=fixes)
    print(dict(total))

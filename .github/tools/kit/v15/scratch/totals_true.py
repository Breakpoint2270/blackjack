"""Practice tables with the real card reader: does listening to the printed totals ever do harm?

For each table: every card that a total changed, every total that does not fit the cards that really lie there, and
every question the session asks about a total.
"""
import sys, time, collections
import cv2, numpy as np
from blackjack_coach.app.session import GameSession
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import *
from blackjack_coach.totals import fits, numbers_in
from blackjack_coach.vision.evaluate import calibration_of
from blackjack_coach.vision.mock.play import mock_scene, workers
from blackjack_coach.vision.mock.referee import Referee
from blackjack_coach.vision.watcher import TableWatcher
import inspect

VALUE = {"A": 1, "J": 10, "Q": 10, "K": 10}
value = lambda label: VALUE.get(label) or int(label)

def session():
    s = GameSession(Rules(decks=8), manual=False)
    return s

def play(job):
    seed, seats, rounds, animated, cover = job
    cv2.setNumThreads(1)
    scene = mock_scene(seed, seats=seats, rules=Rules(), shoes=1, rounds=rounds, animated=animated)
    line = scene.timeline
    style = (scene.look.table.badge, scene.look.table.badge_place, line._badge_style)
    watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=15))
    referee, game = Referee(), session()
    lies = {}   # event id -> real label
    number, frame, last = 0, None, 0.0
    said = wrong = 0
    notes, asked = [], {}
    seconds = []
    while line.finished_at is None or last <= line.finished_at + 2:
        t = number / 15
        line.advance(t)
        if frame is None or line.moved(last, t):
            frame = scene.frame(t)
        start = time.perf_counter()
        events = watcher.process(frame, t)
        seconds.append(time.perf_counter() - start)
        cards, truth = scene.cards_at(t), list(line.truth(t))
        referee.watch(t, truth, cards, events, watcher.places)
        for e in events:
            game.handle(e)
            if isinstance(e, CardRelabelled) and e.total:
                real = referee._card_of.get(e.card_id, 0)
                notes.append(f"{t:.2f} total {e.total} makes card {e.card_id} a {e.label}, it is {referee._truth[real].label if real else None}")
            if isinstance(e, HandTotal):
                said += 1
                real = [referee._card_of.get(i, 0) for i in e.cards]
                values = [value(referee._truth[r].label) for r in real if r]
                if len(values) != len(real) or not fits(numbers_in(e.total) or (), values):
                    wrong += 1
                    notes.append(f"{t:.2f} said {e.total} for {[referee._truth[r].label if r else None for r in real]}")
        now = {(q.zone, q.total, tuple(c.label for c in q.cards)) for q in game.questions() if isinstance(q, TotalQuestion)}
        for q in now - set(asked):
            notes.append(f"{t:.2f} ASKS {q}")
        asked |= dict.fromkeys(now)
        number, last = number + 1, t
    a = referee.score()
    spots = {str(z): [(round(s.offset, 2), s.hits, len(s.votes)) for s in spots if s.trusted] for z, spots in watcher._totals._spots.items()}
    return job, style, a, said, wrong, len(asked), spots, notes, 1000 * sum(seconds) / len(seconds), 1000 * max(seconds)

if __name__ == "__main__":
    rounds, first, count, n_workers = (int(x) for x in sys.argv[1:5])
    jobs = [(first + n, n % 4, rounds, n % 3 != 1, False) for n in range(count)]
    total = collections.Counter()
    with workers(n_workers) as pool:
        for job, style, a, said, wrong, asked, spots, notes, mean, longest in pool.imap(play, jobs):
            print(f"seed {job[0]} seats {job[1]} {'/'.join(map(str, style))} moving {job[3]}: dealt {a.dealt}, missed {a.missed}, twice {a.doubled}, misread {a.misread}, "
                  f"said {said}, not fitting {wrong}, asked {asked}; {mean:.0f} ms, longest {longest:.0f}; {spots}", flush=True)
            for note in notes[:12] + a.notes[:6]: print("        ", note, flush=True)
            total.update(dealt=a.dealt, missed=a.missed, twice=a.doubled, misread=a.misread, said=said, wrong=wrong, asked=asked)
    print(dict(total))

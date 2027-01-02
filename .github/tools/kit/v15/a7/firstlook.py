"""What a recogniser that knows nothing makes of the trainer's table in the middle of a round.

firstlook.py FIRST COUNT SEATS PICTURES [show]: for each game, every time the cards have come to rest, a new recogniser gets
the same picture PICTURES times. Printed: for each rank and each share of it that can be seen, how often it was read."""
import sys
from collections import Counter, defaultdict
import cv2
from multiprocessing import Pool
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.verify.moved_window import mock_scene, themed_look
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.verify import moved_window as mw

def one(args):
    seed, seats, pictures = args
    cv2.setNumThreads(1)
    table = mw.Table(seed, "moved", 2, True, True)
    scene = mock_scene(seed, seats=seats, size=table.size, rules=table.rules, look=themed_look("trainer", seed=seed, seats=seats), rounds=2, animated=True, decision_delay=2.5, times=1.0)
    line = scene.timeline
    model = load_rank_model()
    t, step, out = 0.0, 0.1, []
    before, rest = None, 0.0
    done = set()
    while line.finished_at is None or t < line.finished_at:
        t += step
        line.advance(t)
        cards = scene.cards_at(t)
        now = tuple((c.number, c.rank) for c in cards)
        rest = rest + step if now == before else 0.0
        before = now
        if rest < 0.3 or not cards or now in done:
            continue
        done.add(now)
        cal = Calibration(Rect(0, 0, *table.size), line.dealer_zone, line.player_zone)
        r = Recogniser(cal, model)
        frame = scene.frame(t).copy()
        for n in range(pictures):
            seen = r.observe(frame, n / 15)
        used = set()
        for c in cards:
            x, y, w, h = c.rank
            near = [k for k, s in enumerate(seen.cards) if k not in used and abs(s.box.x + s.box.w / 2 - x - w / 2) < 0.45 * w and abs(s.box.y + s.box.h / 2 - y - h / 2) < 0.5 * h]
            best = min(near, key=lambda k: abs(seen.cards[k].box.x - x), default=None)
            what = "-"
            if best is not None:
                used.add(best)
                what = seen.cards[best].label if seen.cards[best].confidence >= 0.5 else "?" + seen.cards[best].label
            out.append((c.label, c.zone.name, round(c.clear, 3), what, seed, round(t, 1)))
        for k, s in enumerate(seen.cards):
            if k not in used:
                out.append(("none", s.zone.name, 0, s.label if s.confidence >= 0.5 else "?" + s.label, seed, round(t, 1)))
    return out

if __name__ == "__main__":
    first, count, seats, pictures = map(int, sys.argv[1:5])
    with Pool(4) as pool:
        found = [x for part in pool.imap_unordered(one, [(first + n, seats, pictures) for n in range(count)]) for x in part]
    table = defaultdict(Counter)
    for label, zone, share, what, *_ in found:
        if label == "none":
            table["made up"][what] += 1
        else:
            bucket = "all" if share >= 0.995 else f"{int(share * 20) * 5:02d}%"
            table[(label, bucket)]["right" if what == label else "not" if what == "-" else what] += 1
    order = "A 2 3 4 5 6 7 8 9 10 J Q K".split()
    for label in order:
        rows = sorted((k for k in table if isinstance(k, tuple) and k[0] == label), key=lambda k: k[1])
        print(f"{label:>3}", "  ".join(f"{k[1]}: {dict(table[k])}".replace("'", "") for k in rows))
    print("made up", dict(table["made up"]))
    if "show" in sys.argv:
        for x in found:
            if x[0] == "none" or (x[3] not in (x[0], "-")):
                print(x)

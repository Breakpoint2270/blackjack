"""Hands of others that lie still with hidden cards: did each of these go out of sight when a later card came? hidden_hands2.py FIRST COUNT SEATS WxH ROUNDS FACTOR THEME PROCESSES"""
import sys, collections, multiprocessing
sys.path.insert(0, "/tmp/work/v15/scratch")
argv, sys.argv = sys.argv, sys.argv[:1]
import asliv
from blackjack_coach.vision import tracker as tm
def one(job):
    seed, seats, size, rounds, factor, theme = job
    lines = []
    up = tm.Tracker.update
    since, told = {}, set()
    def update(self, seen, *a, **k):
        out = up(self, seen, *a, **k)
        for h in self._hands:
            cards = h.real_cards
            if len(cards) < 2: continue
            state = (tuple(c.id for c in cards), tuple(bool(c.hidden) for c in cards))
            since.setdefault(state, seen.t)
            if seen.t - since[state] > 0.5 and state not in told and any(c.hidden for c in cards):
                told.add(state)
                def how(n, c):
                    if not c.hidden: return ""
                    later = [seen_ for l in cards[n + 1:] for seen_ in [c.seen_at - l.appeared]]
                    ok = any(-0.6 <= d <= 1.0 for d in later)
                    return f"({'ok' if ok else 'NO'}{'U' if c.under else ''} {min(later, key=abs, default=99):.2f})"
                good = not cards[-1].hidden and all("ok" in how(n, c) for n, c in enumerate(cards) if c.hidden)
                lines.append(f"{seed} {seen.t:6.2f} {h.zone.value:6} {'WHOLE' if good else '     '} " + " ".join(f"{c.truth or c.label}{how(n, c)}@{c.box.x}" for n, c in enumerate(cards)))
        return out
    tm.Tracker.update = update
    try: asliv.play(seed, seats, size, rounds, factor, theme)
    finally: tm.Tracker.update = up
    return lines
if __name__ == "__main__":
    first, count, seats, size, rounds, factor, theme, processes = int(argv[1]), int(argv[2]), int(argv[3]), tuple(map(int, argv[4].split("x"))), int(argv[5]), float(argv[6]), argv[7], int(argv[8])
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for lines in pool.imap(one, [(first + n, seats, size, rounds, factor, theme) for n in range(count)]):
            for line in lines: print(line)

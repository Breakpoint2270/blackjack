"""The totals that the table says, for hands of five cards and more or if they do not fit: totals_said.py FIRST COUNT SEATS WxH ROUNDS FACTOR THEME PROCESSES"""
import sys, collections, multiprocessing
sys.path.insert(0, "/tmp/work/v15/scratch")
argv, sys.argv = sys.argv, sys.argv[:1]
import asliv
from blackjack_coach.vision import tracker as tm
from blackjack_coach.totals import fits, numbers_in
def one(job):
    seed, seats, size, rounds, factor, theme = job
    lines, sizes = [], collections.Counter()
    compare = tm.Tracker.compare
    up = tm.Tracker.update
    now = [0.0]
    def update(self, seen, *a, **k):
        now[0] = seen.t
        return up(self, seen, *a, **k)
    def compared(self, said, *a):
        hand = next((h for h in self._hands if {c.id for c in h.real_cards} == set(said.cards)), None)
        out = compare(self, said, *a)
        if hand:
            cards = hand.real_cards
            ok = bool(fits(numbers_in(said.total) or (), [c.value for c in cards]))
            sizes[len(cards), hand.zone.value, ok] += 1
            if len(cards) >= 5 or not ok or out:
                lines.append(f"{seed} {now[0]:6.2f} {hand.zone.value:6} {'fits' if ok else 'DOES NOT FIT'} total {said.total}: " + " ".join((c.truth or c.label) + ("(h)" if c.hidden else "") for c in cards) + "  " + " ".join(type(e).__name__ + getattr(e, "label", "") for e in out))
        return out
    tm.Tracker.update, tm.Tracker.compare = update, compared
    try: dealt, want, got, took = asliv.play(seed, seats, size, rounds, factor, theme)
    finally: tm.Tracker.update, tm.Tracker.compare = up, compare
    lines.append(f"{seed} missed {dict(want - got)} too many {dict(got - want)}")
    return lines, sizes
if __name__ == "__main__":
    first, count, seats, size, rounds, factor, theme, processes = int(argv[1]), int(argv[2]), int(argv[3]), tuple(map(int, argv[4].split("x"))), int(argv[5]), float(argv[6]), argv[7], int(argv[8])
    all_sizes = collections.Counter()
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for lines, sizes in pool.imap(one, [(first + n, seats, size, rounds, factor, theme) for n in range(count)]):
            for line in lines: print(line)
            all_sizes += sizes
    print({f"{k[1]} {k[0]} {'fits' if k[2] else 'NOT'}": v for k, v in sorted(all_sizes.items(), key=lambda x: (x[0][1], x[0][0]))})

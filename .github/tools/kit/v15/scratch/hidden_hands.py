"""Hands that lie still and have hidden cards, and whether their total was said: hidden_hands.py SEED SEATS WxH ROUNDS FACTOR THEME"""
import sys, collections
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
from blackjack_coach.vision import tracker as tm
seed, seats, size, rounds, factor, theme = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
up = tm.Tracker.update
since, told, said = {}, set(), {}
def update(self, seen, *a, **k):
    out = up(self, seen, *a, **k)
    whole = {h.cards for h in self.hands}
    for h in self._hands:
        cards = h.real_cards
        ids = tuple(c.id for c in cards)
        state = (ids, tuple(bool(c.hidden) for c in cards))
        since.setdefault(state, seen.t)
        if seen.t - since[state] > 0.8 and state not in told:
            told.add(state)
            if any(c.hidden for c in cards):
                print(f"{seen.t:6.2f} {h.zone.value:6} " + " ".join(f"{c.truth or c.label}{'(' + ('B' if c.buried else '') + ('U' if c.under else '') + ('O' if c.with_others else '') + ('A' if c.adrift else '') + 'h)' if c.hidden else ''}@{c.box.x}" for c in cards))
    return out
tm.Tracker.update = update
compare = tm.Tracker.compare
def compared(self, total):
    said[total.cards] = total.total
    return compare(self, total)
tm.Tracker.compare = compared
asliv.play(seed, seats, size, rounds, factor, theme)
n = collections.Counter(len(k) for k in said)
print(seed, "totals said by number of cards", dict(sorted(n.items())))

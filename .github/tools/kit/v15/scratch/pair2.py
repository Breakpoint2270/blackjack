from tests.vision.test_tracker import *
import blackjack_coach.vision.tracker as T
orig = T.Tracker._has_moved
def spy(self, card, reading, still_there):
    out = orig(self, card, reading, still_there)
    print("   has_moved", card.label, card.box.x, "->", reading.latest.label, reading.latest.box.x, out)
    return out
T.Tracker._has_moved = spy
o2 = T.Tracker._is_taken
def spy2(self, card):
    out = o2(self, card); print("   taken", card.label, out); return out
T.Tracker._is_taken = spy2
table = Table()
table.show("6p@415,400? Qp@505,400 9d@500,100", pictures=20)
mine = next(h for h in table.tracker.hands if h.zone is Zone.PLAYER)
table.tracker.compare(HandTotal(mine.cards, "20"))
for n in range(17):
    ev = table.show("6p@300,400? Qp@620,400 9d@500,100")
    print(n, ev and type(ev[0]).__name__, [(c.label, c.truth, c.box.x, c.hidden) for h in table.tracker._hands for c in h.cards], [(r.latest.label, r.latest.box.x, r.pictures, r.missed) for r in table.tracker._readings], table.tracker._vanished and "vanished")

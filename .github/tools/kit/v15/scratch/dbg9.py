import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
from blackjack_coach.vision import tracker as T
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
was = T.Tracker._known_there
def spy(self, card, still_there):
    k = was(self, card, still_there)
    if card.label == "J": print("   known there:", card.box, card.zone.value, k and (k.label, k.box, k.zone.value, k.hidden), [round(T._shared(c.box, card.box), 2) for c in self._cards() if c.label == "J"])
    return k
T.Tracker._known_there = spy
table = Felt()
table.show("8d@296,109 7d@345,109 Kd@392,109 Qp@168,225 Jp@195,225 5p@104,219~ 3p@118,219~", pictures=15)
print("---")
for k in range(4):
    ev = table.show("2p@184,219~ Jp@199,219~ 3p@213,219~ 8d@296,109 9p@296,225 Kp@346,225")
    print(short(ev), [(r.latest.label, r.latest.box.x, r.latest.zone.value, r.lately.n, r.doubts.label if r.doubts else None) for r in table.tracker._readings], [(c.label, c.box.x, c.zone.value, c.hidden) for c in table.tracker._cards()])

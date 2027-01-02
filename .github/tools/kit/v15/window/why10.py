import sys
sys.path.insert(0, "/home/user/blackjack-15")
import inspect
from blackjack_coach.vision import tracker as tr
from blackjack_coach.interfaces import Rect, Zone
from tests.vision import test_tracker as tt
base = tt.card("7p@500,400")
from dataclasses import replace
def c(label, zone, x, y, w, h, conf=0.99):
    return replace(tt.card(f"{label}p@500,400"), box=Rect(x, y, w, h), zone=zone, confidence=conf)
P, D, O = Zone.PLAYER, Zone.DEALER, Zone.OTHER
def pic(three, q, six, seven, last):
    return [c("3", O, three, 294, 10, 16), c("Q", O, q, 294, 14, 19), c("6", P, six, 371, 9, 15), c("7", D, seven, 90, 10, 16), c(last[0], P, *last[1:])]
Q = ("Q", 512, 371, 14, 19); T1 = ("10", 505, 371, 21, 16); T2 = ("10", 505, 371, 21, 19); T3 = ("10", 505, 370, 21, 20)
pics = [pic(81, 106, 444, 445, Q), pic(76, 106, 432, 433, Q), pic(75, 106, 428, 429, Q), pic(74, 106, 428, 429, T1), pic(74, 106, 428, 429, T2)] + [pic(74, 106, 428, 429, T3)] * 5
pics = [[x for x in p if "near" not in sys.argv or x.zone is P] for p in pics]
table = tt.Table()
cls = tr.Tracker
def spy(name):
    inner = getattr(cls, name)
    fixed = isinstance(cls.__dict__[name], staticmethod)
    def f(self, *a, **k):
        out = inner(*a, **k) if fixed else inner(self, *a, **k)
        print("      ", name, "->", str(out)[:150])
        return out
    setattr(cls, name, f)
for name in ("_is_new_deal", "_second_thoughts", "_is_dealt_on_top", "_is_left_behind", "_find_misread", "_hand_on_flights"): spy(name)
inner = cls._count
def count(self, reading, *a):
    print("       counted from line", inspect.currentframe().f_back.f_lineno)
    return inner(self, reading, *a)
cls._count = count
print([(k.lineno) for k in []])
for n, p in enumerate(pics):
    events = table.look(p)
    for h in table.tracker._hands: print("   hand", h.zone, [(x.label, "hidden", x.hidden, "buried", x.buried, x.box.x) for x in h.cards])
    print(n, [(type(e).__name__, getattr(e, "label", ""), str(getattr(e, "zone", ""))) for e in events])

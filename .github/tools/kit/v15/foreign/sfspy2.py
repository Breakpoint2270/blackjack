import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from blackjack_coach.app import eyes as E
from blackjack_coach.vision import memory as M
import numpy as np
clock = [0.0]
follow = E._MovingTable.follow
def following(self, taken):
    clock[0] = taken.t
    k = self._memory._print
    before = (self.lost, self._certain, self._chosen, self._unseen, self._missing is None)
    out = follow(self, taken)
    after = (self.lost, self._certain, self._chosen, self._unseen, self._missing is None)
    if before != after: print(f"   SPY {taken.t:5.1f} lost, certain, chosen, unseen, nothing missing: {before} -> {after}", flush=True)
    return out
E._MovingTable.follow = following
inplace = M.TableMemory.in_place
last = [None]
def spied(self, table, covered=()):
    k = self._print
    out = inplace(self, table, covered)
    if out != last[0]:
        last[0] = out
        extra = ""
        if k is not None and k.table.shape == table.shape:
            grey, hid = M._grey(table), np.zeros(table.shape[:2], bool)
            extra = f"enough {k.enough} plain {k.details.compare(grey, hid).share:.2f} there {k.there(table, grey, hid):.2f} faint {k.details.compare(grey, hid, faint=True).share:.2f}/{k.there(table, grey, hid, faint=True):.2f} coloured {k.coloured(table, hid):.2f} cards {[round(c.compare(grey, hid).share, 2) for c in self._cards]} dark {self._dark}"
        print(f"   SPY {clock[0]:5.1f} in place: {out} {extra}", flush=True)
    return out
M.TableMemory.in_place = spied
another = E._MovingTable.is_another
def isanother(self, memory):
    print(f"   SPY {clock[0]:5.1f} another table is mine from now on", flush=True); return another(self, memory)
E._MovingTable.is_another = isanother
other = E._MovingTable._with_other_print
def withother(self, *a):
    print(f"   SPY {clock[0]:5.1f} goes on with other print", flush=True); return other(self, *a)
E._MovingTable._with_other_print = withother
exec(open("/tmp/work/v15/foreign/sfspy.py").read())

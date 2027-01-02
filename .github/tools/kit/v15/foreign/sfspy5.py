import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from blackjack_coach.app import eyes as E
SEED = sys.argv[1]
goto = E._Watch._go_to
def spied(self, there):
    print(f"   SPY {there.t:5.1f} found elsewhere: {there.region}, it was at {self._region}", flush=True); return goto(self, there)
E._Watch._go_to = spied
ar = E._MovingTable._has_another_round
def asked(self, table):
    inner = self._same_round; shown = []
    self._same_round = lambda p: shown.append(inner(p)) or shown[-1]
    out = ar(self, table); self._same_round = inner
    print(f"   SPY {table.t:5.1f} another round? {out}: seen {self.has_been_seen}, missing for {None if self._missing is None else round(table.t - self._missing, 1)}, same round {shown}", flush=True); return out
E._MovingTable._has_another_round = asked
op = E._MovingTable._with_other_print
def other(self, taken, here):
    print(f"   SPY {taken.t:5.1f} goes on with other print", flush=True); return op(self, taken, here)
E._MovingTable._with_other_print = other
same = E._is_same_round
def sp(known, shown):
    print("   SPY known", [(l, r.x, r.y) for l, r in known], "shown", [(l, r.x, r.y) for l, r in shown], flush=True); return same(known, shown)
E._is_same_round = sp
clock = [0.0]
fo = E._MovingTable.follow
def following(self, taken): clock[0] = taken.t; return fo(self, taken)
E._MovingTable.follow = following
gg = E._MovingTable._go_on_at
def go(self, place, taken, here): print(f"   SPY {taken.t:5.1f} goes on at {place} of {taken.region}, here {here}", flush=True); return gg(self, place, taken, here)
E._MovingTable._go_on_at = go
ia = E._MovingTable.is_another
def isa(self, memory): print(f"   SPY {clock[0]:5.1f} is another", flush=True); return ia(self, memory)
E._MovingTable.is_another = isa
from blackjack_coach.vision import memory as M
import numpy as np
ip = M.TableMemory.in_place; last = [None]
def inp(self, table, covered=(), may_be_it=lambda: True):
    k = self._print; out = ip(self, table, covered, may_be_it)
    if out != last[0]:
        last[0] = out; extra = ""
        if k is not None and k.table.shape == table.shape:
            g, h = M._grey(table), np.zeros(table.shape[:2], bool)
            extra = f"enough {k.enough} plain {k.details.compare(g, h).share:.3f} there {k.there(table, g, h):.3f} least {self._least} faint {k.details.compare(g, h, faint=True).share:.2f} cards {[round(c.compare(g, h).share, 2) for c in self._cards]} dark {self._dark}"
        print(f"   SPY {clock[0]:5.1f} in place {out} {extra}", flush=True)
    return out
M.TableMemory.in_place = inp
exec(open("/tmp/work/v15/foreign/samefelt.py").read())

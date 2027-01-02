"""mishaps.py, telling how the app's memory of the table answers: in place or not, by what, and when it is thrown away"""
import sys, runpy
from blackjack_coach.app import eyes
from blackjack_coach.vision import memory
plain, forget, other, another = memory.TableMemory.in_place, memory.TableMemory.forget, eyes._MovingTable._with_other_print, eyes._MovingTable.is_another
state, clock = [None], [0.0]
follow = eyes._MovingTable.follow
def following(self, taken):
    clock[0] = taken.t
    return follow(self, taken)
def asked(self, table, covered=()):
    known = self._print
    there = plain(self, table, covered)
    if there != state[0]:
        state[0] = there
        print(f"   {clock[0]:.1f} s: in place {there}, enough print {known.enough if known is not None else None}, "
              f"coloured {known.coloured(table, memory._mask(table, covered)) if known is not None and known.table.shape == table.shape else None}, cards known {len(self._cards)}, share of the print {known.details.compare(memory._grey(table), memory._mask(table, covered)).share if known is not None and known.table.shape == table.shape else None}, enough from {self._least}, dark {self._dark}", flush=True)
    return there
def thrown(self):
    if clock[0] and getattr(self, "_print", None) is not None:
        print(f"   {clock[0]:.1f} s: what was known is forgotten, by {sys._getframe(1).f_code.co_name}", flush=True)
    return forget(self)
def taken_for(self, *a):
    print(f"   {clock[0]:.1f} s: another table is mine from now on", flush=True)
    return another(self, *a)
memory.TableMemory.in_place, memory.TableMemory.forget = asked, thrown
eyes._MovingTable.follow, eyes._MovingTable.is_another = following, taken_for
sys.argv = ["mishaps.py", *sys.argv[1:]]
runpy.run_path("/tmp/work/review15/a/scripts/mishaps.py", run_name="__main__")

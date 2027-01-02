"""The last card of a closed up hand lies where a covered one of it lay before. Something joins its rank."""
import os, sys, itertools
sys.path.insert(0, os.environ["TREE"])
import inspect, textwrap
import blackjack_coach.vision.tracker as T
def patch(name, old, new):
    src = inspect.getsource(getattr(T.Tracker, name)); assert src.count(old) == 1, src
    exec(compile(textwrap.dedent(src.replace(old, new)), "x", "exec"), T.__dict__); setattr(T.Tracker, name, T.__dict__[name])
mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "first": patch("_known_there", "max(there, key=lambda c: c.seen_at, default=None)", "next(there, None)")
if mode == "min": patch("_known_there", "max(there, key=lambda c: c.seen_at, default=None)", "min(there, key=lambda c: c.seen_at, default=None)")
from tests.vision.test_tracker import *
from collections import Counter
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in events]
bad = total = 0
rest = "6p@420,400 9d@500,100 "
for kind, hand, over, first_seen in itertools.product((Table, Felt, Partly), ("5p@100,400~ 3p@114,400~", "5p@86,400~ 8p@100,400~ 3p@114,400~", "3p@114,400~"), ("2", "K", "3"), (True, False)):
    table = kind()
    table.show(rest + hand, pictures=15)
    table.covered = lambda place: place.box.x < 200
    if kind is Partly: table.show(rest + f"{over}p@{'114' if first_seen else '115'},400~", under=hand, pictures=15)
    else: table.show(rest + (hand.rsplit(" ", 1)[0] + " " if " " in hand and first_seen else "") + f"{over}p@114,400~", pictures=15)
    counted_there = Counter(on_the_table(table.events))
    top = card(f"{over}p@114,400~")
    for box in (Rect(114, 400, 10, 23), Rect(114, 400, 12, 24), Rect(114, 400, 10, 9)):
        for reads in (over, "9"):
            j = replace(top, box=box, label=reads, candidates=((reads, 0.98), ("Q", 0.02)))
            if kind is Partly: table._in_part = [card(c) for c in hand.split()]
            others = [card(c) for c in (rest + " ".join(hand.split()[:-1])).split()]
            e = table.look(others + [j], 15); f = table.look(others + [top], 15)
            total += 1
            if e or f:
                bad += 1; print(kind.__name__, "|", hand, "| over", over, "| seen", first_seen, "|", box.h, reads, "|", say(e), say(f))
print(bad, "of", total)

import os, sys
sys.path.insert(0, os.environ["TREE"])
import inspect, textwrap
import blackjack_coach.vision.tracker as T
def patch(name, old, new):
    src = inspect.getsource(getattr(T.Tracker, name)); assert src.count(old) == 1, src
    exec(compile(textwrap.dedent(src.replace(old, new)), "x", "exec"), T.__dict__); setattr(T.Tracker, name, T.__dict__[name])
if "never" in sys.argv: patch("_as_it_was", "return known.latest if known.height >= 0.9 * beside.height else card", "return card")
if "first" in sys.argv: patch("_known_there", "max(there, key=lambda c: c.seen_at, default=None)", "next(there, None)")
if "min" in sys.argv: patch("_known_there", "max(there, key=lambda c: c.seen_at, default=None)", "min(there, key=lambda c: c.seen_at, default=None)")
from tests.vision.test_tracker import *
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in events]
# one card, as in the test
table = Table(); cards = [card(c) for c in "6p@420,400 10p@500,400 9d@500,100 5p@100,400~ 8p@120,400~".split()]
table.look(cards, 15)
joined = replace(cards[3], box=Rect(100, 400, 10, 23))
print("one:", say(table.look([cards[0], cards[1], cards[2], joined, cards[4]], 15)))
# two at one place
for under_label in ("3", "7"):
  for hand in ("5p@100,400~ 8p@118,400~ {u}p@136,400~", "{u}p@136,400~"):
    for shows in ("", "5p@100,400~ 8p@118,400~"):
        under = hand.format(u=under_label)
        if shows and "5p" not in under: continue
        table = Partly()
        rest = "6p@420,400 9d@500,100 "
        table.show(rest + under, pictures=15)
        table.covered = lambda place: place.label == under_label and place.box.x == 136 or (not shows and place.label in "58")
        table.show(rest + shows + " 2p@137,400~", under=under, pictures=15)
        j = replace(card("2p@137,400~"), box=Rect(137, 400, 10, 23))
        print("two:", under_label, "|", hand, "| also seen", shows, "|", say(table.look([card(c) for c in (rest + shows).split()] + [j], 15)))

import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) + ("?" if getattr(e, "needs_confirmation", False) else "") for e in events]
for height in (20, 24, 26):
    table = Table()
    rest = [card("7p@420,400"), card("9d@500,100"), card("5p@100,400~"), card("8p@120,400~")]
    table.look([*rest, card("6p@500,400")], 5)
    q = replace(card("Qp@500,400"), box=Rect(500, 400, 14, height))
    for n in range(8):
        new = table.look([*rest, q], 15)
        if new: print("height", height, "second", n, say(new))
    print("height", height, "end", on_the_table(table.events))

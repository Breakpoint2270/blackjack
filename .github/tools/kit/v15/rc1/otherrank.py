import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
# another player's small card reads as something else, and larger, for some pictures (the mouse pointer lies on it)
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) + ("?" if getattr(e, "needs_confirmation", False) else "") for e in events]
for height in (14, 20, 23):
    for gap in (0, 2):
        for pictures in (5, 15, 60):
            table = Table()
            cards = [card("6p@420,400"), card("10p@500,400"), card("9d@500,100"), card("5p@100,400~"), card("8p@120,400~")]
            table.look(cards, 15)
            if gap: table.look(cards[:-1], gap)
            odd = replace(card("4p@120,400~"), box=Rect(120, 400, 14, height))
            during = table.look([*cards[:-1], odd], pictures)
            after = table.look(cards, 30)
            print("height", height, "gap", gap, "pictures", pictures, "| during", say(during), "| after", say(after), "| end", sorted(l for l, _ in on_the_table(table.events)) == ["10", "5", "6", "8", "9"])

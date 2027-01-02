"""Another player's two cards lie near where two of mine lay in the last round: right or wrong, by the shift."""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
for label in ("J", "4"):
    for dealer in ("9", "K"):
        for dy in (0, 2, 4, 5, 6, 7, 8, 10):
            row = []
            for dx in range(-10, 21, 2):
                table = Table()
                table.show("Jp@440,400 10p@460,400 9d@500,100 5p@100,393~ 8p@120,393~", pictures=15)
                table.show(f"6p@500,400 7p@520,400 {dealer}d@500,100 {label}p@{440+dx},{400-dy}~ 2p@{460+dx},{400-dy}~", pictures=15)
                now = sorted((c.label, c.zone.value) for c in table.tracker._cards())
                want = sorted([("6", "player"), ("7", "player"), (dealer, "dealer"), (label, "other"), ("2", "other")])
                row.append("." if now == want else "o" if rounds(table.events) == 0 else "x")
            print(label, dealer, f"{dy:3d}", "".join(row))

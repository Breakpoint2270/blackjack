import sys
sys.path.insert(0, ".")
import importlib
m = importlib.import_module("tests.vision.test_watcher")
from blackjack_coach.vision import tracker as tk
new = int(sys.argv[1]); show = m.Show(); T = show.watcher._tracker
show.show(m.Felt()); show.show(m.Felt().card("5h", 300, 380))
def step(what, picture, n):
    for _ in range(n):
        ev = show.show(picture, 1 / 15)
        cards = [(c.label, c.box.x, "hidden" if c.hidden else "", "buried" if getattr(c, "buried", 0) else "") for h in T._hands for c in h.cards]
        reads = [(r.latest.label, r.latest.box.x, round(r.latest.confidence, 2), r.since if hasattr(r, "since") else "") for r in T._readings]
        o = show.watcher._reader.observe(picture.picture(), 0.0)
        print(what, f"{show.t:.2f}", "cards", cards, "readings", reads, "picture", [(c.label, c.box.x, round(c.confidence, 2)) for c in o.cards], m.told(ev))
for old, n in ((298, 2), (290, 1), (300 - (new - 300) // 2, 12)):
    step(f"old at {old}", m.Felt().card("5h", old, 380).card("2c", new, 380), n)

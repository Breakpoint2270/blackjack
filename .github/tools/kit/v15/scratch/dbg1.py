import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
table = Table()
rest = [card("9d@500,100"), card("7p@300,400"), card("6p@320,400")]
print(table.look(rest, 10))
print([ (type(e).__name__, getattr(e,'label',None), e.card_id) for e in table.look([*rest, card("3p@340,400")], 4)])
hit = card("8p@340,400")
print([ (type(e).__name__, getattr(e,'label',None), e.card_id) for e in table.look([*rest, replace(hit, confidence=0.87, candidates=(("8", 0.87), ("3", 0.13)))], 20)])
for n in range(6):
    print([ (type(e).__name__, getattr(e,'label',None), e.card_id) for e in table.look([*rest, replace(hit, confidence=0.999, candidates=(("8", 0.999), ("3", 0.001)))], 1)], [(r.latest.label, r.newest, r.lately.n, round(table.t-r.since,2)) for r in table.tracker._readings])
print(on_the_table(table.events))

"""The failing case of test_watcher: a card slides away from under a new one. python slide.py NEW"""
import sys
sys.path.insert(0, ".")
import importlib
m = importlib.import_module("tests.vision.test_watcher")
from blackjack_coach.vision import tracker as tk
new = int(sys.argv[1])
show = m.Show()
def say(what, events):
    w = show.watcher if hasattr(show, "watcher") else None
    print(what, m.told(events))
say("felt", show.show(m.Felt()))
say("first", show.show(m.Felt().card("5h", 300, 380)))
print([a for a in vars(show)])
for old, seconds in ((298, 0.14), (290, 0.07), (300 - (new - 300) // 2, 0.8)):
    say(f"old at {old} for {seconds}", show.show(m.Felt().card("5h", old, 380).card("2c", new, 380), seconds))

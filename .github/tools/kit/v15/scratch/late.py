import sys
sys.path.insert(0, "tests")
from app.test_session import *
dealt = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "2"))
for how in ("late", "typed in time", "seen"):
    s = play(screen(), *dealt)
    if how == "typed in time": play(s, AddCard(5, Zone.PLAYER))
    if how == "seen": play(s, seen(9, "5"))
    play(s, seen(4, "10", Zone.DEALER), NewRound(9.0))
    if how == "late": play(s, AddCard(5, Zone.PLAYER, hand=0, round=1))
    print(how, [(r.cards, r.chosen.value) for r in records(s, {Action.STAND: 0.1})])

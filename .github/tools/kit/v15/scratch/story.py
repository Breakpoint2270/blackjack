import sys
sys.path.insert(0, "tests")
from blackjack_coach.app.session import GameSession
from blackjack_coach.interfaces import *
s = GameSession(Rules(), manual=False)
s.first_look((CardSeen(1, "5", Zone.PLAYER, 0.0, confidence=.5, needs_confirmation=True, candidates=(("5", .5), ("3", .4))), CardSeen(2, "9", Zone.DEALER, 0.2), CardSeen(3, "5", Zone.PLAYER, 0.3, joins=1)))
s.handle(CorrectCard(1, "3"))
s.handle(ReportAction(Action.STAND))
s.handle(NewRound(3.0))
s.first_look((CardSeen(1, "5", Zone.PLAYER, 0.0),))
s.handle(Shuffle())
s.handle(AddCard(7))
for e in s._journal: print(repr(e)[:400])

import sys; sys.path.insert(0, "/home/user/blackjack-15c/tests/vision"); sys.path.insert(0, "/home/user/blackjack-15c/tests")
from dataclasses import replace
from tests.vision.test_tracker import *
from blackjack_coach.vision.tracker import Tracker
table = Table()
rest = [card(c) for c in ("6p@420,400", "10p@500,400", "9d@500,100", "5o@80,400~", "8o@100,400~")]
table.look(rest, 15)
t = table.tracker
print("two sizes", t._two_sizes, "my size", t._my_size(), "dealer", t._dealer_size(), "theirs", t._their_size(), [(c.label, c.height, c.zone, c.in_my_box) for c in t._cards()], t._card_width)

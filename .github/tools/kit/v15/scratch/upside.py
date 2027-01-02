import sys
sys.path.insert(0, ".")
import cv2
from tests.vision.test_watcher import on_the_lower_edge, learns_the_totals, Show, told
from blackjack_coach.vision.numbers import read_numbers
from blackjack_coach.vision import printed
t = on_the_lower_edge("", "As", "6h").picture()
cv2.imwrite("/tmp/work/v15/shots/upside.png", cv2.resize(t[360:520, 280:440], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
for n in read_numbers(t): print(n)
show = Show()
learns_the_totals(show, on_the_lower_edge)
show.show(on_the_lower_edge("12", "4d", "8h"), 2)
for z, spots in show.watcher._totals._spots.items(): print(z, [(s.from_top, round(s.offset, 3), round(s.size, 3), s.hits, len(s.votes), s.trusted) for s in spots if s.hits])
show.show(Felt := on_the_lower_edge("", "As", "6h"), 3)
print(show.watcher._totals._looks)
print(show.watcher._tracker.hands)

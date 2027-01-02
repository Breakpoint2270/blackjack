import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import blackjack_coach.vision.tracker as tr
old = tr.Tracker._change_seat
def spy(self, card):
    print("   change seat of", card.label, "height", card.height, "full", card.full_height, "best", card.at_its_best.rank_height, "mine", self._my_size(), "dealer", self._dealer_size(), "sizes", self._my_sizes, self._dealer_sizes)
    for c in self._cards(): print("       ", c.zone, c.label, "h", c.height, "small", c.latest.small, "odd", c.odd, "hidden", c.hidden, "away", c.away if hasattr(c, "away") else None)
    return old(self, card)
tr.Tracker._change_seat = spy
sys.argv = ["zone_debug.py"] + sys.argv[1:]
exec(open("/tmp/work/v15/scratch/zone_debug.py").read())

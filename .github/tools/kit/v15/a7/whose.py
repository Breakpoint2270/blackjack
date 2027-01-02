"""Why a card changes its owner: what _is_anothers sees. whose.py SEED KIND TRAINERS FROM TO"""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision.tracker import Tracker, _distance, _TAILED
seed, kind, trainers, start, end = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
now = [0.0]
process = mc.TableWatcher.process
class Enough(Exception): pass
def watched(self, frame, t):
    now[0] = t
    if t > end: raise Enough
    return process(self, frame, t)
mc.TableWatcher.process = watched
old = Tracker._is_anothers
def asked(self, card, label, beside=None):
    said = old(self, card, label, beside)
    if start <= now[0] <= end and label in _TAILED:
        near = sorted((c for c in (self._cards() if beside is None else beside) if c.latest is not card), key=lambda c: _distance(c.box, card.box))[:4]
        print(f"{now[0]:6.2f} {label} {card.box.x},{card.box.y} {card.box.w}x{card.box.h} -> {said} | by height {self._is_small(card.rank_height, label)} mine {self._my_size()} dealer {self._dealer_size()} theirs {self._their_size()} tails {[round(t, 2) for t in self._tails[label]]} near",
              " ".join(f"{c.label}{'~' if c.latest.small else ''}{c.zone.value[0]} h{c.height} x{c.box.x} d{_distance(c.box, card.box):.0f}" for c in near))
    return said
Tracker._is_anothers = asked
try:
    mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))
except Enough:
    pass

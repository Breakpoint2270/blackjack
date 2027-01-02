"""What _as_it_was decided, in one table of the check with moving cards. asit.py SEED KIND TRAINERS FROM TO"""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision.tracker import Tracker, _distance
seed, kind, trainers, start, end = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
now = [0.0]; watcher = [None]
process = mc.TableWatcher.process
class Enough(Exception): pass
def watched(self, frame, t):
    now[0] = t; watcher[0] = self
    if t > end: raise Enough
    return process(self, frame, t)
mc.TableWatcher.process = watched
old = Tracker._as_it_was
def asked(self, card, picture, still_there):
    new = old(self, card, picture, still_there)
    if start <= now[0] <= end:
        known = self._known_there(card, picture, still_there)
        if known is None or card.rank_height > 1.1 * known.latest.rank_height + 1 or card.label != known.label:
            say = "None" if known is None else f"{known.label} {known.zone} h{known.height:.1f} latest {known.latest.rank_height} small {known.latest.small}"
            if known is not None:
                say += f" unchanged {watcher[0]._unchanged(known.latest, card.box)}"
            elif "-k" in sys.argv: return new
            print(f"{now[0]:6.2f} {card.label} {card.box.x},{card.box.y} {card.box.w}x{card.box.h} {card.zone} conf {card.confidence:.2f} | known {say} -> {'kept' if new is not card else 'new'} "
                  + ("" if known is None else "beside " + " ".join(f"{c.label}{'~' if c.latest.small else ''} h{c.height:.0f} d{_distance(c.box, known.box):.0f}" for c in sorted((c for c in self._cards() if c is not known), key=lambda c: _distance(c.box, known.box))[:4])))
    return new
Tracker._as_it_was = asked
reseat = Tracker._reseat
try:
    print(mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers)))
except Enough:
    pass

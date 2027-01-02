"""One table of the check with moving cards, with every event. mctrace.py SEED KIND TRAINERS [ROUND]"""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.interfaces import *
seed, kind, trainers = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
handle = mc.GameSession.handle
process = mc.TableWatcher.process
now = [0.0, None]
def watched(self, frame, t):
    now[:] = t, self
    return process(self, frame, t)
mc.TableWatcher.process = watched
def told(self, e):
    place = now[1].places.get(getattr(e, "card_id", -1))
    print(f"{now[0]:6.2f} {type(e).__name__:14} {getattr(e, 'label', '')} {getattr(e, 'zone', '')} #{getattr(e, 'card_id', '')} {getattr(e, 'hands', '')} {getattr(e, 'total', '')} {place or ''}")
    return handle(self, e)
mc.GameSession.handle = told
print(mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers)))

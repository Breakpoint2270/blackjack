"""What was read in each picture. mcreads.py SEED KIND TRAINERS FROM TO"""
import sys; sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from blackjack_coach.verify import moving_cards as mc
seed, kind, trainers, a, b = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
process = mc.TableWatcher.process
def watched(self, frame, t):
    events = process(self, frame, t)
    if a <= t <= b:
        seen = self.last_observation
        print(f"{t:6.2f}", " ".join(f"{c.label}{str(c.zone)[0]}@{c.box.x},{c.box.y},{c.box.w}x{c.box.h}:{c.confidence:.2f}" for c in (seen.cards if seen else ())), "=>", *(f"{type(e).__name__}{getattr(e, 'label', '')}" for e in events))
    return events
mc.TableWatcher.process = watched
mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))

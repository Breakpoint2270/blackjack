"""Saves pictures of a table of the check, and prints what was read near a place. mcsave_f.py SEED KIND TRAINERS T X Y W H TIMES OUT"""
import sys; sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
import cv2
from blackjack_coach.verify import moving_cards as mc
seed, kind, trainers, at, x, y, w, h, times, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), *(int(v) for v in sys.argv[5:10]), sys.argv[10]
process = mc.TableWatcher.process
class Done(Exception): pass
def watched(self, frame, t):
    events = process(self, frame, t)
    if t >= at - 1e-6:
        cv2.imwrite(out, cv2.resize(frame[y:y + h, x:x + w], None, fx=times, fy=times, interpolation=cv2.INTER_NEAREST))
        for c in self.last_observation.cards:
            if x <= c.box.x <= x + w and y <= c.box.y <= y + h: print(c.label, c.box, c.confidence, getattr(c, "rank_height", None), getattr(c, "face", None), getattr(c, "laid_on", None))
        raise Done
    return events
mc.TableWatcher.process = watched
try: mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))
except Done: pass

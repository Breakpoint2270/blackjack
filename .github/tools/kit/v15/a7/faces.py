"""The rank and the face of each card that is read. faces.py SEED KIND TRAINERS FROM TO [OUT_PNG_PREFIX]"""
import sys, cv2
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision import tracker as tr
seed, kind, trainers, since, until = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
out = sys.argv[6] if len(sys.argv) > 6 else None
process = mc.TableWatcher.process
now = [0.0]
def watched(self, frame, t):
    now[0] = t
    if t > until: raise SystemExit
    if out and t >= since: cv2.imwrite(f"{out}{t:.2f}.png", frame)
    return process(self, frame, t)
mc.TableWatcher.process = watched
update = tr.Tracker.update
def told(self, seen, *a, **k):
    if since <= now[0]:
        print(f"{now[0]:.2f}", *(f"{c.label}{c.zone.name[0]} rank {c.box.x},{c.box.y} {c.box.w}x{c.box.h} face {(c.face.x, c.face.y, c.face.w, c.face.h) if getattr(c, 'face', None) else None};" for c in seen.cards))
    return update(self, seen, *a, **k)
tr.Tracker.update = told
mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))

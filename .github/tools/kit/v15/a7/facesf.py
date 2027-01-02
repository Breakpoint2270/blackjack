"""The ranks and the faces of all cards at some moments. facesf.py SEED KIND TRAINERS T..."""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from blackjack_coach.verify import moving_cards as mc
seed, kind, trainers, times = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", [float(t) for t in sys.argv[4:]]
process = mc.TableWatcher.process
class Enough(Exception): pass
def watched(self, frame, t):
    out = process(self, frame, t)
    if times and t >= times[0]:
        times.pop(0)
        print(f"{t:6.2f}", " ".join(f"{c.label}{c.zone.value[0]}{'~' if c.small else ''}@{c.box.x},{c.box.y} {c.box.w}x{c.box.h} face {c.face.x},{c.face.y} {c.face.w}x{c.face.h}{' laid on' if c.laid_on else ''};" for c in self._observation.cards))
    if not times: raise Enough
    return out
mc.TableWatcher.process = watched
try: mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))
except Enough: pass

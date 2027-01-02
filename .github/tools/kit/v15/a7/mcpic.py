"""Save the pictures at these moments. mcpic.py SEED KIND TRAINERS OUT T..."""
import sys, cv2
from blackjack_coach.verify import moving_cards as mc
seed, kind, trainers, out, times = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4], [float(x) for x in sys.argv[5:]]
process = mc.TableWatcher.process
def watched(self, frame, t):
    for x in list(times):
        if t >= x:
            times.remove(x); cv2.imwrite(f"{out}-{x}.png", cv2.resize(frame, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    return process(self, frame, t)
mc.TableWatcher.process = watched
mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))

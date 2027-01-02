import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from blackjack_coach.app import eyes as E
n = [0]
goto = E._Watch._go_to
def spied(self, there):
    print(f"   SPY {there.t:5.1f} found elsewhere: {there.region}, it was at {self._region}, known {self._look is not None}", flush=True)
    import cv2; n[0] += 1; cv2.imwrite(f"/tmp/work/v15/foreign/found_{sys.argv[0][-3:]}_{SEED}_{n[0]}.png", there.picture)
    return goto(self, there)
E._Watch._go_to = spied
import builtins
SEED = sys.argv[1]
exec(open("/tmp/work/v15/foreign/samefelt.py").read())

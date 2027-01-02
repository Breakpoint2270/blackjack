"""What does the recogniser say of one picture of a window game, and why is a card not read?
why.py SEED MISHAP ROUNDS ANIMATED TRAINERS T"""
import sys, pickle
import numpy as np, cv2
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision import recogniser as R
seed, mishap, rounds, animated, trainers, at = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1", float(sys.argv[6])
now = [0.0]
go_on = mw._Game._go_on
def going(self, t):
    now[0] = t
    go_on(self, t)
mw._Game._go_on = going
observe = R.Recogniser.observe
def told(self, frame, t):
    out = observe(self, frame, t)
    if now[0] >= at:
        print("t", now[0], frame.shape, "observe:", [(c.label, c.box.x, c.box.y, c.box.w, c.box.h, round(c.confidence, 2)) for c in out.cards])
        cv2.imwrite(f"/tmp/work/v15/rc1/why_{seed}_{at}.png", frame)
        fresh = R.Recogniser(self._calibration, self.model) if hasattr(self, "_calibration") else None
        if fresh:
            print("fresh one:", [(c.label, c.box.x, c.box.y, c.box.w, c.box.h, round(c.confidence, 2)) for c in observe(fresh, frame, t).cards])
        pickle.dump((frame, self), open(f"/tmp/work/v15/rc1/why_{seed}.pkl", "wb"))
        raise SystemExit
    return out
R.Recogniser.observe = told
mw.play(mw.Table(seed, mishap, rounds, animated, trainers))

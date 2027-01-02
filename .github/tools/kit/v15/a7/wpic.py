"""The table as it is drawn at a moment of a window game. wpic.py SEED MISHAP ROUNDS ANIMATED TRAINERS T OUT"""
import sys, cv2
from blackjack_coach.verify import moved_window as mw
seed, mishap, rounds, animated, trainers, at, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1", float(sys.argv[6]), sys.argv[7]
go_on = mw._Game._go_on
def going(self, t):
    go_on(self, t)
    if t >= at:
        cv2.imwrite(out, self._table_now)
        raise SystemExit
mw._Game._go_on = going
mw.play(mw.Table(seed, mishap, rounds, animated, trainers))

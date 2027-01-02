"""Which questions are open in a window game. asked.py SEED MISHAP ROUNDS ANIMATED TRAINERS"""
import sys
from blackjack_coach.verify import moved_window as mw
seed, mishap, rounds, animated, trainers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1"
hear = mw._Game._hear
last = [None]
def heard(self, watch, name, value):
    hear(self, watch, name, value)
    now = [repr(q)[:230] for q in self.session.questions()]
    if now != last[0]:
        last[0] = now
        print(f"{self._pictures / mw.FPS:7.2f} {now}")
mw._Game._hear = heard
print(mw.play(mw.Table(seed, mishap, rounds, animated, trainers)))

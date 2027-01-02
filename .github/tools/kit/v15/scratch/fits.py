"""How well the unshifted left part fits compared with the best of the shifted ones: fits.py SEED SEATS WxH ROUNDS FACTOR THEME"""
import sys, pickle
sys.path.insert(0, "/tmp/work/v15/scratch")
import cv2, asliv
from blackjack_coach.vision import pieces, watcher
notes = []; now = []
real = cv2.matchTemplate
class Cv:
    def __getattr__(self, n): return getattr(cv2, n)
    def matchTemplate(self, a, b, m):
        out = real(a, b, m); now.append(float(out.max())); return out
pieces.cv2 = Cv()
do = pieces.piece_of
def noted(frame, card, place):
    now.clear(); out = do(frame, card, place)
    if now: notes.append((now[0], max(now), out is not None, card.label, place.label, card.box.h))
    return out
watcher.piece_of = noted
s = sys.argv
asliv.play(int(s[1]), int(s[2]), tuple(map(int, s[3].split("x"))), int(s[4]), float(s[5]), s[6])
import numpy as np
a = np.array([(x, y) for x, y, *_ in notes]); yes = np.array([n[2] for n in notes])
print(s[1:], len(notes), "calls", yes.sum(), "yes; first fit of the yes:", np.round(np.sort(a[yes, 0])[:6], 3), "first fit where best >= .95:", np.round(np.sort(a[a[:, 1] >= .95, 0])[:6], 3), "largest gain by shifting", round(float((a[:, 1] - a[:, 0]).max()), 3), "share with first < .7:", round(float((a[:, 0] < .7).mean()), 2), "< .6:", round(float((a[:, 0] < .6).mean()), 2), "< .8:", round(float((a[:, 0] < .8).mean()), 2))

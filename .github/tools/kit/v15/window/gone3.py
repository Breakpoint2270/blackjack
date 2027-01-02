"""Prints the map of squares whenever something is said to have gone: gone3.py SEED KIND ANIMATED FROM TO"""
import sys
import cv2, numpy as np
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem
cv2.setNumThreads(1)
seed, kind, animated, first, last = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
game = m._Game(m.Table(seed, kind, 3, animated))
compare = mem._gone

def picture_of(k, table, visible):
    colours, both, strange = mem._compare(k, table, visible)
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    as_it_was = cv2.inRange(cv2.absdiff(k.table, table), (0, 0, 0), (mem._SAME,) * 3)
    same = both & ~strange
    same &= cv2.resize(as_it_was, mem._cells(table), interpolation=cv2.INTER_AREA) >= 255 * mem._UNCHANGED
    for row in range(places.shape[0]):
        print("   ", "".join("." if not both[row, c] else ("-" if same[row, c] else "~") if not strange[row, c] else chr(64 + places[row, c] % 60) for c in range(places.shape[1])))
    counts = np.zeros((3, number), int)
    down, across = (np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])
    for inside, outside in (down, down[::-1], across, across[::-1]):
        pairs = strange[inside] & same[outside]
        place = places[inside][pairs]
        then, now = (np.abs(s[inside] - s[outside]).max(axis=2)[pairs] > mem._SAME_COLOUR for s in (k.colours, colours))
        for count, chosen in zip(counts, (then & ~now, now & ~then, ~then & ~now)):
            count += np.bincount(place[chosen], minlength=number)
    for n in range(1, number): print("   ", chr(64 + n % 60), "gone, come, neither", counts[:, n].tolist(), "squares", int((places == n).sum()))

def showing(known, table, visible):
    out = compare(known, table, visible)
    now = game._pictures / m.FPS
    if first <= now <= last and out.any():
        print(f"{now:.2f} wrong share {out.mean():.3f}", sys._getframe(1).f_code.co_name)
        picture_of(known, table, visible)
    return out
mem._gone = showing
take = game.take
class Done(Exception): pass
def taking(timeout):
    if game._pictures / m.FPS > last: raise Done
    return take(timeout)
game.take = taking
try: game.play()
except Done: pass

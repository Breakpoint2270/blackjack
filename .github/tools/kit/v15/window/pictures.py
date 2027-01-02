"""The screen at several times of a game: pictures.py SEED KIND ANIMATED OUTPREFIX T1 T2 ..."""
import sys
import cv2
from blackjack_coach.verify import moved_window as m
cv2.setNumThreads(1)
seed, kind, animated, prefix = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
times = sorted(float(a) for a in sys.argv[5:])
game = m._Game(m.Table(seed, kind, 3, animated))
take = game.take
class Done(Exception): pass
def taking(timeout):
    got = take(timeout)
    now = game._pictures / m.FPS
    while times and now >= times[0] - 1e-6:
        t = times.pop(0)
        picture = game.desktop.picture(game._table_now, m.Rect(0, 0, *m.SCREEN)).copy()
        for r, c in ((game.watch.region, (0, 0, 255)), (game.desktop.table, (0, 255, 255))):
            cv2.rectangle(picture, (r.x, r.y), (r.right - 1, r.bottom - 1), c, 3 if c[1] == 0 else 1)
        cv2.imwrite(f"{prefix}_{t:.2f}.png", cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        print(t, "at", game.desktop.table, "app", game.watch.region, flush=True)
    if not times: raise Done
    return got
game.take = taking
try: game.play()
except Done: pass

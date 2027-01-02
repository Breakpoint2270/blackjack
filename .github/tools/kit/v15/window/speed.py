import time, numpy as np, sys, cv2
sys.path.insert(0, "/home/user/blackjack-15")
from blackjack_coach.vision import memory as mem
from tests.vision import test_memory as tm
cv2.setNumThreads(1)
game = tm.round_of(2_900_600)
a, b = game[len(game)//3], game[len(game)//2]
known = mem.TableMemory(); known.remember(a.picture, 0.0, a.cards)
k, table, v = known._print, b.picture, np.ones(a.picture.shape[:2], bool)
def timed(name, f, n=15):
    f(); best = 1e9
    for _ in range(n):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    print(f"{name}: {best * 1000:.2f} ms")
timed("whole", lambda: mem._gone(k, table, v))
timed("compare", lambda: mem._compare(k, table, v))
timed("colours", lambda: mem._mean_colours(table))
timed("absdiff max", lambda: (cv2.absdiff(k.table, table).max(axis=2) <= 14).astype(np.float32))
def fast():
    d = cv2.absdiff(k.table, table)
    c = cv2.split(d)
    return cv2.max(cv2.max(c[0], c[1]), c[2])
timed("absdiff cv2", fast)
def faster():
    d = cv2.absdiff(k.table, table)
    o = cv2.inRange(d, (0, 0, 0), (14, 14, 14))
    return cv2.resize(o, mem._cells(table), interpolation=cv2.INTER_AREA)
timed("inRange", faster)
timed("known resize", lambda: cv2.resize(v.astype(np.float32), mem._cells(table), interpolation=cv2.INTER_AREA))
timed("last resize", lambda: cv2.resize(np.zeros(mem._cells(table)[::-1], np.uint8), (table.shape[1], table.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool))
timed("in place", lambda: known.in_place(table))
timed("details outside", lambda: k.details.outside(np.zeros(table.shape[:2], bool)))

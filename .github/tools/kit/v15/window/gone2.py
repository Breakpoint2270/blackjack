"""The steps of a test, with the squares: gone2.py SEED SIZE DARK STEP"""
import sys
sys.path[:0] = ["/home/user/blackjack-15/src", "/home/user/blackjack-15"]
import cv2, numpy as np
from blackjack_coach.vision import memory as mem
from tests.vision import test_memory as tm

def picture_of(k, table, visible):
    colours, both, strange = mem._compare(k, table, visible)
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    same = both & ~strange
    as_it_was = (cv2.absdiff(k.table, table).max(axis=2) <= mem._SAME).astype(np.float32)
    same &= cv2.resize(as_it_was, mem._cells(table), interpolation=cv2.INTER_AREA) >= mem._UNCHANGED
    for row in range(places.shape[0]):
        print("   ", "".join("." if not both[row, c] else ("-" if same[row, c] else "~") if not strange[row, c] else chr(64 + places[row, c]) for c in range(places.shape[1])))
    counts = np.zeros((3, number), int)
    down, across = (np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])
    for inside, outside in (down, down[::-1], across, across[::-1]):
        pairs = strange[inside] & same[outside]
        place = places[inside][pairs]
        then, now = (np.abs(s[inside] - s[outside]).max(axis=2)[pairs] > mem._SAME_COLOUR for s in (k.colours, colours))
        for count, chosen in zip(counts, (then & ~now, now & ~then, ~then & ~now)):
            count += np.bincount(place[chosen], minlength=number)
    for n in range(1, number): print("   ", chr(64 + n), "gone, come, neither", counts[:, n].tolist(), "squares", int((places == n).sum()))

compare = mem._gone
def showing(known, table, visible):
    out = compare(known, table, visible)
    print("compared: wrong share", round(float(out.mean()), 3))
    picture_of(known, table, visible)
    return out
mem._gone = showing
if sys.argv[1] == "back":
    game = tm.round_of(2_900_600)
    moment = next(m for m in game[len(game) // 3 :] if len(m.cards) >= 3)
    window, known = tm.letter(700, 560), mem.TableMemory()
    for n, place in enumerate(((50, 60), (tm.WIDTH, 60), (200, 130))):
        now = tm.desk(moment.picture)
        tm.put(now, window, tm.WAS[0] + place[0], tm.WAS[1] + place[1])
        there = known.in_place(tm.region(now))
        print("step", n, "in place", there)
        if there: known.remember(tm.region(now), float(n), moment.cards if n == 1 else [])
else:
    seed, size, dark, step = int(sys.argv[1]), eval(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4])
    game = tm.round_of(seed)
    table = game[len(game) // 2]
    window = tm.letter(round(size[0] * tm.WIDTH), round(size[1] * tm.HEIGHT))
    window = np.where(window < 128, 220, 45).astype(np.uint8) if dark else window
    x, y = (tm.WIDTH - window.shape[1]) // 2, (tm.HEIGHT - window.shape[0]) // 2
    known = mem.TableMemory()
    for n, way in enumerate((0, step)):
        covered = table.picture.copy()
        tm.put(covered, window, x + way, y)
        print("step", n)
        known.remember(covered, float(n))
    print("last")
    known.remember(table.picture, 2.0, table.cards)
    cv2.imwrite("/tmp/work/v15/window/gone.png", np.vstack([covered, table.picture, known.look.picture]))

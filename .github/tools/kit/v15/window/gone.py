"""Why is it not forgotten? The pairs around each place."""
import sys
sys.path[:0] = ["/home/user/blackjack-15/src", "/home/user/blackjack-15"]
import cv2, numpy as np
from blackjack_coach.vision import memory as mem
from tests.vision import test_memory as tm
seed, size, dark = int(sys.argv[1]), eval(sys.argv[2]), sys.argv[3] == "1"
game = tm.round_of(seed)
table = game[len(game) // 2]
window = tm.letter(round(size[0] * tm.WIDTH), round(size[1] * tm.HEIGHT))
window = np.where(window < 128, 220, 45).astype(np.uint8) if dark else window
x, y = (tm.WIDTH - window.shape[1]) // 2, (tm.HEIGHT - window.shape[0]) // 2
covered = table.picture.copy()
tm.put(covered, window, x, y)
known = mem.TableMemory()
known.remember(covered, 0.0)
known.remember(table.picture, 2.0, table.cards)
look = known.look
bad = (look.picture != table.picture).any(axis=2) & look.known
print("bad pixels", bad.sum(), "of", look.known.sum())
ys, xs = np.nonzero(bad)
print("bad x", xs.min(), xs.max(), "y", ys.min(), ys.max(), "window", x, y, window.shape)
visible = ~(mem._mask(table.picture, map(mem._with_shadow, table.cards)))
k = mem._Print.of(covered, np.ones(covered.shape[:2], bool))
colours, both, strange = mem._compare(k, table.picture, visible)
number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
for row in range(places.shape[0]):
    print("".join("." if not both[row, c] else "-" if not strange[row, c] else chr(64 + places[row, c]) for c in range(places.shape[1])))
cv2.imwrite("/tmp/work/v15/window/gone.png", np.vstack([covered, table.picture, look.picture]))

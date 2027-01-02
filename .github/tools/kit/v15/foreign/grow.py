import sys; sys.path.insert(0, ".")
from tests.app.test_eyes import *
from blackjack_coach.vision import finder as F
from blackjack_coach.vision.memory import TableLook
d = Desk(); empty = d.window; wide = empty.shape[1]
d.window = empty.copy()
for x, y in product(range(10, wide - 50, 60), (60, 140)):
    cv2.rectangle(d.window, (x, y), (x + 48, y + 70), (250, 250, 250), -1); cv2.putText(d.window, "8", (x + 6, y + 30), 0, 0.9, (20, 20, 160), 2)
d.times = 1.2; look = d.as_shown().copy(); cv2.imwrite("/tmp/work/v15/foreign/grow.png", look)
f = F.TableFinder(TableLook(look, np.ones(look.shape[:2], bool)))
d.times, d.window = 1.5, empty; s = d.screen()
plain = f._print_on
def spy(*a):
    r = plain(*a); print("print", np.count_nonzero(f._print), "there", int(r[1].sum()), "missing", int(r[2].sum()), "most", f._most_missing); return r
f._print_on = spy
print(f.find(s[:700, :1000]))

import sys
sys.path.insert(0, ".")
from tests.vision.test_finder import *
from blackjack_coach.vision import finder as F
orig = TableFinder._print_on
def spy(self, *a):
    part, there, bare = orig(self, *a)
    self.numbers = (len(there), int(there.sum()), int(bare.sum()), np.bincount(part[bare], minlength=24).reshape(4, 6).tolist(), np.bincount(part[there], minlength=24).reshape(4, 6).tolist()); self.raw = (part, there, bare, a)
    return part, there, bare
TableFinder._print_on = spy
for th in ("mobile", "web", "trainer", "classic"):
    f = TableFinder(look_of(th)); pic, cards = table(th, 9.0)
    for at in ((0, 0), (913, 437), (-180, 300), (1200, 600)):
        shown, place = screen(pic, *at)
        r = f.find(shown); n, t, b, parts, tp = f.numbers
        print(th, at, "found" if r else "NOT FOUND", f"visible {n} there {t} bare {b} = {b / (b + t):.3f}", "bare by part", parts if r is None else "", flush=True)
        if r is None and len(sys.argv) > 1:
            part, there, bare, (grey, scr, seen, times, x, y) = f.raw
            yy, xx = np.nonzero((np.hypot(*F._slopes(f._table)) >= F._EDGE) & f._known & (cv2.warpAffine(seen.astype(np.float32), np.float32([[times, 0, x], [0, times, y]]), (f._table.shape[1], f._table.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.99))
            print("   bare box", xx[bare].min(), xx[bare].max(), yy[bare].min(), yy[bare].max())
            out = cv2.cvtColor(f._table, cv2.COLOR_GRAY2BGR); out[yy[bare], xx[bare]] = (0, 0, 255); out[yy[there], xx[there]] = (0, 255, 0)
            cv2.imwrite(f"/tmp/work/v15/foreign/four_{th}_{at[0]}.png", np.vstack([out, cv2.resize(pic, out.shape[1::-1], interpolation=cv2.INTER_AREA)]))

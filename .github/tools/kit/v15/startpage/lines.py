"""Time of each step within symbols_on_paper for real pictures.   python lines.py SEED SEATS WIDTH"""
import sys, time
import cv2, numpy as np
from blackjack_coach.interfaces import Rules
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
import blackjack_coach.vision.symbols as S
seed, seats, W = (int(a) for a in sys.argv[1:4]); H = round(W * 806 / 1512); cv2.setNumThreads(1)
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=1, decision_delay=1.0)
pics, t = [], 0.0
while len(pics) < 12:
    s.timeline.advance(t); t += 0.6; pics.append(S.darkness_image(s.frame(t).copy()))
def timed(f, n=3):
    a = time.perf_counter()
    for _ in range(n): r = f()
    return (time.perf_counter() - a) / n * 1000, r
tot = {}
def add(name, ms): tot[name] = tot.get(name, 0) + ms
for dark in pics:
    ms, _ = timed(lambda: S.symbols_on_paper(dark)); add("ALL", ms)
    ms, paper = timed(lambda: S._paper_brightness(dark)); add("paper brightness", ms)
    ms, (rows, start, end) = timed(lambda: S._where_paper_is(paper)); add("where paper is", ms)
    ms, (d, p) = timed(lambda: (dark[rows, start:end], paper[rows, start:end])); add("rows taken out", ms)
    add("share of pixels left", d.size / dark.size)
    add("share of paper blocks", float((paper >= S.MIN_PAPER).mean()))
    n, lab = cv2.connectedComponents((cv2.dilate((paper[::4, ::4] >= S.MIN_PAPER).astype(np.uint8), np.ones((3, 3), np.uint8))), connectivity=8)
    add("islands", n - 1)
    for limits in S._LIMITS:
        ms, ink = timed(lambda: cv2.compare(d, cv2.LUT(p, limits), cv2.CMP_LT) & 1); add("ink", ms)
        ms, (spots, pieces, ink2) = timed(lambda: S._spots_and_paper(ink)); add("spots and paper", ms)
        border = cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
        ms, o = timed(lambda: S._outlines(border)); add("  outlines (once)", ms); add("  number of outlines", len(o[0]) / 3)
        ms, total = timed(lambda: cv2.integral(ink2)); add("integral", ms)
        ms, b = timed(lambda: S._beside_pictures(ink2, spots)); add("beside pictures", ms)
        sp = S._letters(spots); sp = sp[S._ink_around(total, sp) < 0.45]; sp = np.concatenate([sp, S._letters(b)])
        ms, f = timed(lambda: np.concatenate([sp, S._tens(sp), S._tens_that_touch(d, sp)])); add("tens", ms)
        ms, so = timed(lambda: (S._is_solid(total, f), S._ink_around(total, f))); add("solid, free", ms)
        ms, _ = timed(lambda: S._in_the_middle(f, sp[~so[0][: len(sp)]], pieces)); add("in the middle", ms)
for k, v in tot.items(): print(f"{v / len(pics):8.2f}  {k}")

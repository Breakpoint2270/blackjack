"""What is left of a picture with a start page on it once the page has gone, and of other things at that place?
python measure.py FIRST COUNT"""
import sys, random
from multiprocessing import Pool
import numpy as np, cv2
def page_on(out, what, W, H):
    out = out.copy()
    if what in ("dialog", "dark", "light dialog"):
        if what != "light dialog": out = (out * 0.45).astype(np.uint8)
    if what in ("dialog", "picture", "light dialog"):
        x, y, w, h = (round(v) for v in ((0, 0, W, 0.55 * H) if what == "picture" else (0.28 * W, 0.2 * H, 0.44 * W, 0.6 * H)))
        out[y:y + h, x:x + w] = (40, 30, 120) if what == "picture" else (245, 245, 245)
        for n, text in enumerate(("Welcome to Blackjack!", "6 decks, blackjack pays 3 to 2", "Dealer stands on soft 17", "START GAME")):
            cv2.putText(out, text, (x + 30, y + 50 + 60 * n), 0, 0.9, (240, 240, 240) if what == "picture" else (30, 30, 30), 2, cv2.LINE_AA)
    if what == "betting":
        for n, colour in enumerate(((40, 40, 200), (40, 160, 40), (30, 30, 30), (160, 60, 140))):
            c = round(W * (0.36 + 0.09 * n)), round(0.72 * H)
            cv2.circle(out, c, 34, colour, -1, cv2.LINE_AA); cv2.circle(out, c, 34, (240, 240, 240), 4, cv2.LINE_AA)
        cv2.putText(out, "Place your bet and press DEAL", (round(0.27 * W), round(0.45 * H)), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out
def table(seed, kind, seats=1):
    from blackjack_coach.vision.mock.looks import random_look, themed_look
    from blackjack_coach.vision.mock.play import mock_scene
    W, H = (1104, 588) if kind == "trainer" else (1000, 640)
    look = themed_look("trainer", seed=seed, seats=seats) if kind == "trainer" else random_look(seed, seats=seats)
    s = mock_scene(seed, look=look, seats=seats, size=(W, H), rounds=1); s.timeline.advance(0.0); first = s.frame(0.0).copy()
    s.timeline.advance(2.0); return first, s.frame(2.0).copy()
def job(args):
    seed, kind = args; cv2.setNumThreads(1)
    from blackjack_coach.vision import memory as M
    empty, later = table(seed, kind); H, W = empty.shape[:2]; rng = random.Random(seed); rows = []
    other, other_later = table(seed + 777777, "random"); other = cv2.resize(other, (W, H))
    desk = np.full((H, W, 3), 60, np.uint8)
    for y in range(24, H, 24): cv2.putText(desk, "Please find the minutes attached. " * 4, (12, y), 0, 0.5, (200, 200, 200), 1)
    for what in ("dialog", "light dialog", "dark", "picture", "betting"):
        m = M.TableMemory(); page = page_on(empty, what, W, H)
        assert m.in_place(page); m.remember(page, 0.0, []); m.remember(page, 2.0, []); k = m._print
        dx, dy = rng.choice([(40, 0), (0, 30), (200, 90), (-300, 20)])
        moved = np.full_like(page, 60); src = page[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]; moved[max(0, dy):max(0, dy) + src.shape[0], max(0, dx):max(0, dx) + src.shape[1]] = src
        for now, picture in (("table", empty), ("first cards", later), ("other table", other), ("text", desk), ("moved", moved)):
            g, hid = M._grey(picture), np.zeros(picture.shape[:2], bool)
            f, p = k.details.compare(g, hid, faint=True), k.details.compare(g, hid)
            rows.append((kind, seed, what, now, k.enough, round(f.share, 3), *f.parts, round(p.share, 3), *p.parts, round(k.there(picture, g, hid, faint=True), 3), round(k.there(picture, g, hid), 3), round(k.details.brighter(g), 2), M.TableMemory.in_place(m, picture)))
    return rows
if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as pool:
        for rows in pool.imap(job, [(s, kind) for s in range(first, first + count) for kind in ("trainer", "random")]):
            for r in rows: print(*r, sep="\t", flush=True)

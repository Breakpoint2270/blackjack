"""As measure.py, but: how much of it is there to the letter, once it has been made brighter by what the fitting details say?
python measure2.py FIRST COUNT"""
import sys
sys.argv, ARGS = ["x"], sys.argv[1:]
exec(open("/tmp/work/v15/startpage/measure.py").read().split("def job(args):")[0])
def job(args):
    seed, kind = args; cv2.setNumThreads(1)
    from blackjack_coach.vision import memory as M
    empty, later = table(seed, kind); H, W = empty.shape[:2]; rng = random.Random(seed); rows = []
    other, other_later = table(seed + 777777, "random"); other = cv2.resize(other, (W, H))
    desk = np.full((H, W, 3), 60, np.uint8)
    for y in range(24, H, 24): cv2.putText(desk, "Please find the minutes attached. " * 4, (12, y), 0, 0.5, (200, 200, 200), 1)
    for what in ("dialog", "light dialog", "dark", "picture", "betting"):
        m = M.TableMemory(); page = page_on(empty, what, W, H); m.in_place(page); m.remember(page, 0.0, []); k = m._print; d = k.details
        dx, dy = rng.choice([(40, 0), (0, 30), (200, 90), (-300, 20)])
        moved = np.full_like(empty, 60); src = empty[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]; moved[max(0, dy):max(0, dy) + src.shape[0], max(0, dx):max(0, dx) + src.shape[1]] = src
        for now, picture in (("table", empty), ("first cards", later), ("other table", other), ("text", desk), ("moved", moved)):
            g, hid = M._grey(picture), np.zeros(picture.shape[:2], bool)
            f = d.compare(g, hid, faint=True); y, x = d.y[f.seen], d.x[f.seen]
            here, beside = g[y, x].astype(np.float32), g[y - d.up[f.seen], x - d.left[f.seen]].astype(np.float32)
            then, then_b = d.grey[f.seen], d.beside[f.seen]; fit = f.same
            r = float(np.median(np.abs(here - beside)[fit] / np.maximum(1, np.abs(then - then_b)[fit]))) if fit.any() else 0.0
            exact = (np.abs(here - np.minimum(255, r * then)) <= 14) & (np.abs(beside - np.minimum(255, r * then_b)) <= 14)
            share = M._Compared(exact, d.left[f.seen] == 1, d.part[f.seen], f.seen)
            rows.append((kind, seed, what, now, round(r, 2), round(share.share, 3), *share.parts))
    return rows
if __name__ == "__main__":
    first, count = int(ARGS[0]), int(ARGS[1])
    with Pool(4) as pool:
        for rows in pool.imap(job, [(s, kind) for s in range(first, first + count) for kind in ("trainer", "random")]):
            for r in rows: print(*r, sep="\t", flush=True)

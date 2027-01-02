"""rest.py FIRST COUNT PROCESSES [ROUNDS] [TIMES]: cards that lie still and are not read, over many looks. One line for each."""
import os, sys
sys.path.insert(0, os.environ["TREE"] + "/src")
import time
import cv2
def one(job):
    seed, rounds, times = job
    cv2.setNumThreads(1)
    from blackjack_coach.vision.evaluate import calibration_of
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.ranks import load_rank_model
    from blackjack_coach.vision.reader import CardReader
    unknown = ((), (), (), ("font",), (), ("layout",))[seed % 6]
    scene = mock_scene(seed, seats=seed // 6 % 4, held_out=unknown, rounds=rounds, animated=False, times=times)
    line, reader = scene.timeline, CardReader(calibration_of(scene), load_rank_model())
    cards, strange, before, t, last, pictures = {}, {}, None, 0.0, 0.0, 0
    while line.finished_at is None or t <= line.finished_at + 0.5:
        line.advance(t)
        there = [c for c in scene.cards_at(t) if c.flat and c.resting and c.label]
        now = frozenset((c.number, c.rank, round(c.clear, 2)) for c in there)
        if now != before and there:
            seen = list(reader.observe(scene.frame(t), t).cards); pictures += 1
            for c in there:
                x, y, w, h = c.rank
                near = [r for r in seen if abs(r.box.center[0] - x - w / 2) <= 0.6 * max(w, h) and abs(r.box.center[1] - y - h / 2) <= 0.6 * h]
                mine = min(near, key=lambda r: abs(r.box.center[0] - x - w / 2)) if near else None
                if mine: seen.remove(mine)
                k = cards.setdefault(c.number, [c, 0, 0, [], t])
                if c.clear >= 0.9:
                    k[1] += 1; k[2] += mine is not None and mine.label == c.label
                if mine is None and c.clear >= 0.9: k[3].append(f"{t:.2f} none")
                elif mine is not None and mine.label != c.label: k[3].append(f"{t:.2f} {mine.label}:{mine.confidence:.2f}")
            for r in seen:
                strange.setdefault((r.label, r.box.x // 8, r.box.y // 8), f"{t:.2f} {r.label}:{r.confidence:.2f} at {r.box.x},{r.box.y},{r.box.w}x{r.box.h}")
        before, last = now, t
        t = round(t + 0.1, 1)
    out = []
    for n, (c, seen_in, right, notes, t0) in sorted(cards.items()):
        if seen_in and not right:
            out.append(f"seed {seed} {' '.join(unknown)} seats {seed // 6 % 4} #{n} {c.label} {c.suit} {c.zone.value} at {c.rank[0]:.0f},{c.rank[1]:.0f} {c.rank[2]:.0f}x{c.rank[3]:.0f}: in {seen_in} pictures never right ({'; '.join(notes[:3])})")
    phantoms = [f"seed {seed} {' '.join(unknown)} phantom {v}" for v in strange.values()]
    return seed, len(cards), pictures, out, phantoms
if __name__ == "__main__":
    import multiprocessing
    first, count, processes = map(int, sys.argv[1:4]); rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 12; times = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    began, cards, pictures, lost, odd = time.time(), 0, 0, 0, 0
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for seed, n, p, out, phantoms in pool.imap(one, [(first + k, rounds, times) for k in range(count)]):
            cards += n; pictures += p; lost += len(out); odd += len(phantoms)
            for text in out + phantoms: print(text, flush=True)
    print(f"{count} looks from {first}, {cards} cards in {pictures} pictures: {lost} never read, {odd} phantoms, {time.time() - began:.0f} s", flush=True)

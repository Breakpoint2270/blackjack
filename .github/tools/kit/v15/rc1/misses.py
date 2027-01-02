"""Resting, wholly visible cards that are not read at random tables, and why.   misses.py FIRST COUNT MOMENTS PROCESSES [times]"""
import sys, random
from multiprocessing import Pool
import numpy as np, cv2
cv2.setNumThreads(1)
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.evaluate import calibration_of, mock_scene, random_moments
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.interfaces import FACE_LABELS, Rect

def one(args):
    seed, moments, times = args
    scene = mock_scene(seed, seats=seed % 4, times=times)
    reader = Recogniser(calibration_of(scene), load_rank_model())
    cards = missed = 0; notes = []; done = set()
    for t in random_moments(scene, moments, seed):
        frame = scene.frame(t); seen = reader.observe(frame, t); dark = None
        for card in scene.cards_at(t):
            if not (card.resting and card.flat and card.clear >= 0.999): continue
            cards += 1
            x, y, w, h = card.rank
            near = [r for r in seen.cards if abs(r.box.center[0] - x - w / 2) <= 0.6 * max(w, h) and abs(r.box.center[1] - y - h / 2) <= 0.6 * h]
            if any(r.label == card.label for r in near): continue
            missed += 1
            key = (card.label, card.suit, round(x), round(y))
            if key in done: continue
            done.add(key)
            dark = darkness_image(frame) if dark is None else dark
            fx, fy, fw, fh = card.face
            paper = float(np.quantile(dark[int(fy):int(fy + fh), int(fx):int(fx + fw)], 0.9))
            boxes = [Rect(round(x) + a, round(y) + b, max(2, round(w) + c), max(3, round(h) + d)) for a in (-1, 0) for b in (-1, 0) for c in (0, 1, 2) for d in (0, 1, 2)]
            ch = reader._read(dark, [(b, paper) for b in boxes])[1]
            k = FACE_LABELS.index(card.label); best = int(ch[:, k].argmax())
            shapes = [s for s in reader._shapes(frame, len(frame)) if abs(s.symbol.box.center[0] - x - w / 2) <= 0.6 * max(w, h) and abs(s.symbol.box.center[1] - y - h / 2) <= 0.6 * h]
            top = max(shapes, key=lambda s: s.chances.max(), default=None)
            at_corner = [s.symbol.box for s in shapes if s.symbol.box.x - fx <= 2 and s.symbol.box.y - fy <= 2]
            notes.append(f"{seed} {t:.1f} {card.label}{card.suit[:1]} rank ({x:.0f},{y:.0f},{w:.0f},{h:.0f}) from the corner ({x - fx:.1f},{y - fy:.1f}) radius {scene.look.card.corner if hasattr(scene.look.card, 'corner') else '?'}"
                         f" | read as {[(r.label, round(r.confidence, 2)) for r in near]} | the true box reads {card.label} {ch[best, k]:.3f} | shapes {len(shapes)}, best {(FACE_LABELS[int(top.chances.argmax())], round(float(top.chances.max()), 2), tuple(top.symbol.box)[:4] if not hasattr(top.symbol.box, 'x') else (top.symbol.box.x, top.symbol.box.y, top.symbol.box.w, top.symbol.box.h)) if top else None} | in the corner {len(at_corner)}")
    return cards, missed, notes

if __name__ == "__main__":
    first, count, moments, processes = map(int, sys.argv[1:5]); times = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    with Pool(processes) as pool:
        total = [0, 0, 0]
        for cards, missed, notes in pool.imap_unordered(one, [(s, moments, times) for s in range(first, first + count)]):
            total[0] += cards; total[1] += missed; total[2] += len(notes)
            for n in notes: print(n, flush=True)
        print("resting cards", total[0], "not read", total[1], "different ones", total[2])

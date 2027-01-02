"""Cards that are read rightly, but with a box that is much too high or too low.   tall.py FIRST COUNT MOMENTS PROCESSES trainer|random BRIGHTNESS"""
import sys
from multiprocessing import Pool
from collections import Counter
import numpy as np, cv2
cv2.setNumThreads(1)
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.evaluate import calibration_of, random_moments
from blackjack_coach.verify.moved_window import mock_scene, themed_look
from blackjack_coach.vision.recogniser import Recogniser

def one(args):
    seed, moments, kind, bright = args
    scene = mock_scene(seed, seats=seed % 4, rounds=8, look=themed_look("trainer", seed=seed, seats=seed % 4), size=(1512, 806)) if kind == "trainer" else mock_scene(seed, seats=seed % 4)
    reader = Recogniser(calibration_of(scene), load_rank_model())
    cards = 0; notes = []; done = set()
    for t in random_moments(scene, moments, seed):
        frame = scene.frame(t)
        if bright != 1: frame = (frame * bright + 0.5).astype(np.uint8)
        seen = reader.observe(frame, t)
        for card in scene.cards_at(t):
            if not (card.resting and card.flat and card.clear >= 0.6): continue
            x, y, w, h = card.rank
            if card.face[2] > card.face[3]: continue
            near = [r for r in seen.cards if r.label == card.label and abs(r.box.x - x) <= 0.3 * h and abs(r.box.y - y) <= 0.3 * h]
            if not near: continue
            cards += 1
            r = near[0]
            if not 0.8 <= r.box.h / h <= 1.25:
                key = (card.label, card.suit, round(x), round(y))
                if key in done: continue
                done.add(key)
                notes.append(f"{kind} {seed} {t:.1f} {card.label}{card.suit[:1]} rank ({x:.0f},{y:.0f},{w:.0f},{h:.0f}) clear {card.clear:.2f} read with box {(r.box.x, r.box.y, r.box.w, r.box.h)} {r.confidence:.2f}")
    return cards, notes

if __name__ == "__main__":
    first, count, moments, processes = map(int, sys.argv[1:5]); kind, bright = sys.argv[5], float(sys.argv[6])
    with Pool(processes) as pool:
        total, many = 0, 0
        for cards, notes in pool.imap_unordered(one, [(s, moments, kind, bright) for s in range(first, first + count)]):
            total += cards; many += len(notes)
            for n in notes: print(n, flush=True)
        print(kind, bright, "cards", total, "with a wrong height", many)

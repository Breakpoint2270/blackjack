"""Single pictures of games, read by the app's reader: lists every mistake, so that two versions can be compared with diff.

python single_pictures.py FIRST NUMBER [--moments M] [--seconds LIMIT] [--only four|tight|sizes] [--large] [--trainer] [--seats N]
four: only looks with the rank in both upper corners, tight: only looks in which the next card of a hand covers a part of the rank,
sizes: only looks where other players' cards are smaller
"""
import argparse, sys, time
from collections import Counter
import cv2
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Rules
from blackjack_coach.vision.evaluate import Tally, calibration_of, compare
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision.ranks import load_rank_model
from blackjack_coach.vision.reader import CardReader

p = argparse.ArgumentParser()
p.add_argument("first", type=int); p.add_argument("number", type=int)
p.add_argument("--moments", type=int, default=4); p.add_argument("--seconds", type=float, default=50); p.add_argument("--seats", type=int)
p.add_argument("--only"); p.add_argument("--large", action="store_true"); p.add_argument("--trainer", action="store_true")
p.add_argument("--times", type=float, default=1.0)
o = p.parse_args()
cv2.setNumThreads(1)
begin, total, looks, mixed = time.time(), Tally(), 0, Counter()
for seed in range(o.first, o.first + o.number):
    if time.time() - begin > o.seconds:
        break
    seats = seed % 4 if o.seats is None else o.seats
    how = dict(look=themed_look("trainer", seed=seed, seats=seats), size=(1512, 806), rules=Rules(decks=6, double_after_split=True)) if o.trainer else {}
    scene = mock_scene(seed, seats=seats, times=o.times, **how)
    look = scene.look if hasattr(scene, "look") else scene.timeline.look
    if o.only == "four" and not look.card.four_corners:
        continue
    if o.only == "sizes" and look.others_scale >= 0.95:
        continue
    if o.only == "tight":
        h = look.card.height
        room = look.card.rank_height * h * 1.0
        if min(look.my_fan.dx * look.card.aspect * h if look.my_fan.kind != "cascade" else 1e9, look.dealer_fan.dx * look.card.aspect * h) > 1.35 * room:
            continue
    looks += 1
    reader = CardReader(calibration_of(scene), load_rank_model())
    for t in random_moments(scene, o.moments, seed):
        tally = compare(reader.observe(scene.frame(t), t), scene.cards_at(t), VisionConfig().ask_below, f"seed {seed}, {t:.2f} s")
        for note in tally.notes:
            print(note)
        total += tally
print(f"== {looks} looks, {total.pictures} pictures, visible {total.visible}: right {total.right}, missed {total.missed}, misread {total.misread}, phantoms {total.phantoms}; "
      f"covered {total.covered}, read rightly {total.covered_right}; {dict(total.mix_ups)}", flush=True)

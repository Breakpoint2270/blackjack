"""What the look-alike of the 1 is labelled as, and a sheet of such pieces."""
import sys
import numpy as np, cv2, random
from functools import partial
from blackjack_coach.vision import train_numbers as tn
from blackjack_coach.vision.mock.samples import written
from blackjack_coach.vision.mock.looks import families
fonts = (*families(), *tn.FANCY)
found, left_out = [], 0
for seed in range(3000):
    picture, places = written(seed, fonts, tn._phrase, letters=True)
    flags = [(t, b) for t, b in places if t == tn._FLAG_1]
    if not flags: continue
    for t, b in flags:
        if b.width() > tn._SHORT_FLAG * b.height(): left_out += 1
    ones = [p for p, label in tn.labelled_pieces(picture, flags) if label == "1"]
    found += ones[:2]
print(len(found), "pieces as a 1;", left_out, "too wide")
found = found[:160]
while len(found) % 20: found.append(np.zeros_like(found[0]))
sheet = np.vstack([np.hstack(found[i:i+20]) for i in range(0, len(found), 20)])
cv2.imwrite("/tmp/work/v15/shots/flag_ones.png", cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))

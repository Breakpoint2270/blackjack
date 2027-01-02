import sys
sys.path.insert(0, ".")
import cv2, numpy as np
from tests.vision.test_numbers import *
from blackjack_coach.vision.mock.looks import families
for held in (False, True):
    for family in families(held_out=held):
        wrong = []
        for size in (13, 17, 24):
            for text in TOTALS:
                out = read(lettering(text, size, family)[0])
                if out != [text]: wrong.append((size, text, out))
        print("HELD OUT" if held else "known", family, len(wrong), "of", 3 * len(TOTALS), wrong[:9])
pics = []
for family, text in (("JetBrains Mono", "14"), ("JetBrains Mono", "3+"), ("JetBrains Mono", "13"), ("URW Gothic", "11"), ("URW Gothic", "13"), ("Inter Display", "17"), ("Liberation Sans", "IOU")):
    pics.append(cv2.resize(lettering(text, 24, family)[0], (300, 120), interpolation=cv2.INTER_NEAREST))
cv2.imwrite("/tmp/work/v15/shots/letters.png", np.vstack(pics))

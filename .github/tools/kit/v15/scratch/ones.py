"""How a 1 looks in every font, and how sure the reader is of an 11."""
import sys
sys.path.insert(0, "/home/user/blackjack-15")
import numpy as np, cv2
from tests.vision.test_numbers import lettering
from blackjack_coach.vision.numbers import read_numbers
from blackjack_coach.vision.mock.looks import families
from blackjack_coach.vision.train_words import FANCY
rows = []
for name, fonts in (("known", families()), ("fancy", FANCY), ("unknown", families(held_out=True))):
    for f in fonts:
        got = []
        for size in (13, 17, 24):
            pic, _ = lettering("11", size, f)
            got.append(next(((n.text, round(n.confidence, 2)) for n in read_numbers(pic)), None))
        print(name, f, got)
    strip = [cv2.resize(lettering("1 7/17", 30, f)[0], (260, 110)) for f in fonts]
    while len(strip) % 6: strip.append(np.zeros_like(strip[0]))
    rows += [np.hstack(strip[i:i+6]) for i in range(0, len(strip), 6)]
cv2.imwrite("/tmp/work/v15/shots/ones.png", np.vstack(rows))

import sys
sys.path.insert(0, "/home/user/blackjack-15")
import numpy as np, cv2
from tests.vision.test_numbers import lettering
from blackjack_coach.vision.numbers import read_numbers
rows = []
for bold in (False, True):
    for f in ("DejaVu Sans", "Inter", "Liberation Sans", "URW Gothic"):
        row = []
        for t in ("11 17", "\u02e5\u02e5 \u02e57", "\u2142\u2142 \u21427", "\u0131\u0131 \u01317", "\ua780\ua780"):
            pic, _ = lettering(t, 40, f, bold=bold)
            pic = pic[40:150, 60:330]
            canvas = np.zeros((110, 270, 3), np.uint8); canvas[:pic.shape[0], :pic.shape[1]] = pic
            row.append(canvas)
        rows.append(np.hstack(row))
cv2.imwrite("/tmp/work/v15/shots/look_alike.png", np.vstack(rows))
for t in ("\u02e5\u02e5", "\u02e57"):
    for size in (13, 17, 24):
        print(repr(t), size, [(n.text, round(n.confidence, 2)) for n in read_numbers(lettering(t, size)[0])])

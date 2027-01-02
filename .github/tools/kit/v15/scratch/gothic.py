import sys
sys.path.insert(0, "/home/user/blackjack-15")
import numpy as np, cv2
from tests.vision.test_numbers import lettering, TOTALS
from blackjack_coach.vision.numbers import read_numbers, cut_up, built_in, LABELS, SHORTEST, LONGEST, _most_likely
from blackjack_coach.vision.lettering import find_lettering
from blackjack_coach.vision.mock.looks import families
family = sys.argv[1] if len(sys.argv) > 1 else "URW Gothic"
for text in ("11", "1/11", "17", "21"):
    for size in (13, 15, 17, 19, 22, 30):
        pic, _ = lettering(text, size, family)
        print(text, size, [(n.text, round(n.confidence, 3)) for n in read_numbers(pic)])
pic, _ = lettering("11", 17, family)
net = built_in()
for found in find_lettering(pic, SHORTEST, LONGEST):
    for view in found.views:
        line = cut_up(view)
        if not line.pieces: continue
        ch = net.predict_proba(np.stack([p.look for p in line.pieces]))
        print(view.box, _most_likely(line, ch))
        for p, c in zip(line.pieces, ch):
            top = np.argsort(-c)[:3]
            print("   ", p.first, p.last, round(p.left, 1), round(p.right, 1), [(LABELS[k], round(float(c[k]), 3)) for k in top])
cv2.imwrite("/tmp/work/v15/shots/gothic.png", cv2.resize(pic, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))

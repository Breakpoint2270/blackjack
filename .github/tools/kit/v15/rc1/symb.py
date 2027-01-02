"""What the symbol finder offers at a place, level by level.   symb.py SEED WHEN LIGHT X0 Y0 X1 Y1"""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_mock_trainer import *
from blackjack_coach.vision import symbols as S
seed, when, light = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); x0, y0, x1, y1 = map(int, sys.argv[4:8])
scene = scene_of(seed, g.basic_strategy, seats=3)
for t in moments(scene, 60, step=1.7):
    if abs(t - when) > 0.06: continue
    frame = (scene.frame(t) * light + 0.5).astype(np.uint8)
    dark = S.darkness_image(frame)
    paper = S._paper_brightness(dark)
    print("paper there", np.unique(paper[y0:y1, x0:x1])[-6:], "limits", [int(l[int(paper[y0 + 5, x0 + 5])]) for l in S._LIMITS])
    inside = lambda boxes: [tuple(int(v) for v in b) for b in boxes if x0 - 3 <= b[0] and y0 - 3 <= b[1] and b[0] + b[2] <= x1 + 3 and b[1] + b[3] <= y1 + 3]
    for limits in S._LIMITS:
        ink = cv2.compare(dark, cv2.LUT(paper, limits), cv2.CMP_LT) & 1
        spots, pieces, ink2 = S._spots_and_paper(ink.copy())
        print("spots", inside(spots), "letters", inside(S._letters(spots)), "beside", inside(S._letters(S._beside_pictures(ink2, spots))))
    got = S.symbols_on_paper(dark)
    print("all", inside(got.boxes))
    break

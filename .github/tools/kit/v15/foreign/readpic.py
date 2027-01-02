import sys, cv2
from blackjack_coach.interfaces import Calibration, Rect
from blackjack_coach.vision.watcher import CardReader
p = cv2.imread(sys.argv[1]); box = [int(a) for a in sys.argv[2].split(",")]
for times in [float(a) for a in sys.argv[3:]]:
    q = cv2.resize(p, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC) if times != 1 else p
    r = CardReader(Calibration(Rect(0, 0, q.shape[1], q.shape[0]), (0.2, 0.0, 0.6, 0.45), (0.2, 0.45, 0.6, 0.55)))
    o = r.observe(q, 0.0)
    print(times, [(c.label, round(c.confidence, 2), round(c.box.x / times), round(c.box.y / times), c.box.w, c.box.h) for c in o.cards if box[0] <= c.box.x / times <= box[2] and box[1] <= c.box.y / times <= box[3]])

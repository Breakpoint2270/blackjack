import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
from totals_play import *
scene = mock_scene(7700005, seats=1, rules=Rules(), shoes=1, rounds=8, animated=True)
line = scene.timeline
plain = load_rank_model()
class Spy:
    labels = LABELS
    def predict_proba(self, patches):
        out = plain.predict_proba(patches)
        for p, q in zip(patches, out):
            top = np.argsort(q)[::-1][:3]
            if NOW[0] > 30.5: print(f"{NOW[0]:.2f}", p.shape, [(LABELS[i], round(float(q[i]), 3)) for i in top]); SAVED.append(np.asarray(p))
        return out
NOW, SAVED = [0.0], []
watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=15), Spy())
number, frame, last = 0, None, 0.0
while last < 31.4:
    t = number / 15; NOW[0] = t
    line.advance(t)
    if frame is None or line.moved(last, t): frame = scene.frame(t)
    for e in watcher.process(frame, t):
        if t > 30: print(f"{t:.2f}", e, watcher.places.get(getattr(e, "card_id", None)))
    number, last = number + 1, t
cv2.imwrite("/tmp/work/v15/shots/queen.png", frame)
print(frame.shape, calibration_of(scene))
for c in scene.cards_at(last): print(c)
if SAVED:
    print(SAVED[0].dtype, SAVED[0].min(), SAVED[0].max())
    row = np.hstack([cv2.resize((255 * (p - p.min()) / max(1e-6, p.max() - p.min())).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST) for p in SAVED[:8]])
    cv2.imwrite("/tmp/work/v15/shots/queen_patches.png", row)

import sys, cv2, numpy as np
rows = []
for stem in sys.argv[2:]:
    a = cv2.imread(f"/tmp/work/v15/finder/phantom_{stem}_look.png"); b = cv2.imread(f"/tmp/work/v15/finder/phantom_{stem}_screen.png")
    b = cv2.resize(b, None, fx=a.shape[0] / b.shape[0], fy=a.shape[0] / b.shape[0], interpolation=cv2.INTER_AREA)
    rows.append(cv2.copyMakeBorder(np.hstack([a, b]), 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 255)))
wide = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, wide - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
out = np.vstack(rows); cv2.imwrite(sys.argv[1], cv2.resize(out, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))

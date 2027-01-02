import sys, cv2, numpy as np
out, scale, *files = sys.argv[1:]
rows = []
for f in files:
    p = cv2.imread(f)
    p = cv2.resize(p, None, fx=float(scale), fy=float(scale), interpolation=cv2.INTER_AREA)
    cv2.putText(p, f.split("_")[-1], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    rows.append(p)
half = (len(rows) + 1) // 2
if len(rows) % 2: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(out, np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:])]))

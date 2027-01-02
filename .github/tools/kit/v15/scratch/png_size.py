import sys, time, cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1])
for at in (300, 900, 1500, 2000):
    cap.set(cv2.CAP_PROP_POS_FRAMES, at)
    ok, f = cap.read()
    if not ok: continue
    line = [str(at), str(f.shape)]
    for level in (1, 3, 6, 9):
        t = time.perf_counter(); b = cv2.imencode(".png", f, [cv2.IMWRITE_PNG_COMPRESSION, level])[1]
        line.append(f"L{level}: {len(b)/1e6:.2f} MB {time.perf_counter()-t:.2f}s")
    print("  ".join(line), flush=True)

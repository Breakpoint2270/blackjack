import time, cv2, numpy as np
cv2.setNumThreads(1)
rng = np.random.default_rng(0)
for kind in (np.float32, np.uint8):
    a = rng.integers(0, 120, (1500, 128)).astype(kind)
    for n in (6000, 12000, 18000):
        b = rng.integers(0, 120, (n, 128)).astype(kind)
        s = time.perf_counter(); cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2); print(kind.__name__, n, f"{time.perf_counter() - s:.2f} s")

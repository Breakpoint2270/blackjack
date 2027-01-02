import sys, time
import cv2, numpy as np, random
cv2.setNumThreads(1)
W, H = 1920, 1080
def page(seed):
    rng = random.Random(seed); out = np.full((H, W, 3), 250, np.uint8)
    for column in range(0, W, 620):
        for y in range(20, H, 22):
            if rng.random() < 0.9:
                cv2.putText(out, "".join(rng.choice("abcdefghijklmnopqrstuvwxyz     ") for _ in range(60)), (column + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    return out
grey = cv2.cvtColor(page(0), cv2.COLOR_BGR2GRAY)[:1024, :1024]
def t(f, n=3):
    best = 9
    for _ in range(n):
        s = time.perf_counter(); r = f(); best = min(best, time.perf_counter() - s)
    return best, r
sift = cv2.SIFT_create(contrastThreshold=0.025)
a, k = t(lambda: sift.detect(grey, None)); print(f"detect {a*1000:.0f} ms, {len(k)}")
some = sorted(k, key=lambda s: -s.response)[:3000]
a, _ = t(lambda: sift.compute(grey, some[:100])); print(f"compute 100: {a*1000:.0f} ms")
a, _ = t(lambda: sift.compute(grey, some)); print(f"compute 3000: {a*1000:.0f} ms")
flat = np.full((1024, 1024), 200, np.uint8)
a, k2 = t(lambda: sift.detect(flat, None)); print(f"detect in an empty one {a*1000:.0f} ms, {len(k2)}")
a, _ = t(lambda: (np.float32([s.pt for s in k]), np.float32([s.response for s in k]))); print(f"lists {a*1000:.0f} ms")
a, _ = t(lambda: cv2.KeyPoint_convert(k)); print(f"convert {a*1000:.0f} ms")

"""Where the time of a search goes, and what tiles would change."""
import random, resource, sys, time
import cv2, numpy as np
cv2.setNumThreads(1)
W, H = int(sys.argv[1]), int(sys.argv[2])
def page(seed):
    rng = random.Random(seed); out = np.full((H, W, 3), 250, np.uint8)
    for column in range(0, W, 620):
        for y in range(20, H, 22):
            if rng.random() < 0.9:
                cv2.putText(out, "".join(rng.choice("abcdefghijklmnopqrstuvwxyz     ") for _ in range(60)), (column + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    return out
grey = cv2.cvtColor(page(0), cv2.COLOR_BGR2GRAY)
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
def timed(f):
    s = time.perf_counter(); r = f(); return time.perf_counter() - s, r
side = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.025)
if not side:
    allof = cv2.SIFT_create(contrastThreshold=0.025)
    a, kp = timed(lambda: allof.detect(grey, None)); print(f"detect all {a:.2f} s, {len(kp)} spots")
    a, (k, d) = timed(lambda: sift.detectAndCompute(grey, None)); print(f"detect and compute the best 6000 {a:.2f} s")
else:
    edge = 64; n = 0; total = 0.0; many = 0
    for y in range(0, H, side):
        for x in range(0, W, side):
            part = grey[max(0, y - edge): y + side + edge, max(0, x - edge): x + side + edge]
            a, (k, d) = timed(lambda: sift.detectAndCompute(part, None)); total += a; n += 1; many += len(k)
    print(f"{n} tiles of {side}: {total:.2f} s, {many} spots")
print(f"peak {peak():.0f} MB")

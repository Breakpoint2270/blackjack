import time, pickle, glob, numpy as np
import cv2; cv2.setNumThreads(1)
from blackjack_coach.vision import memory as M
import sys
for a in (5, 100, 104, 110):
    try: m, f = pickle.load(open(f"/tmp/work/v15/foreign/cache/a{a}.pkl", "rb"))
    except FileNotFoundError: continue
    if m._print is None: continue
    n = 60; t = time.perf_counter()
    for _ in range(n): assert m.in_place(f)
    print(a, "in_place", round((time.perf_counter() - t) / n * 1000, 2), "ms")

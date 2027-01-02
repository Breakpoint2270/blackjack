import sys, time
import numpy as np
sys.path.insert(0, ".")
from tests.vision.test_watcher import Show, first_deal
for clock in (time.thread_time, time.thread_time):
    show = Show()
    pictures = [first_deal().picture(), first_deal().card("5c", 368, 380).picture()]
    def seconds(picture):
        start = clock(); show.show(picture, 1 / 15); return clock() - start
    a = [seconds(pictures[n % 2]) for n in range(12)]; b = [seconds(pictures[1]) for _ in range(30)]
    print(clock.__name__, "changed", np.round(1000 * np.array(a), 1), "same", np.round(1000 * np.array(b), 1), "ratio", round(float(np.median(a) / np.median(b)), 1))

import time, numpy as np
import blackjack_coach.vision.network as net
from blackjack_coach.vision import train_numbers as tn
pairs = tn._texts(range(500))
pictures, labels = np.array([p for p, _ in pairs]), np.array([x for _, x in pairs])
print(len(labels), "pieces", flush=True)
marks = []
old = net._portions
def portions(*a):
    marks.append(time.perf_counter())
    yield from old(*a)
net._portions = portions
net.fit(net.untrained(tn.LABELS, tn.SIZE, tn._HIDDEN), pictures, labels, epochs=12, rate=2e-3)
marks.append(time.perf_counter())
print("seconds per epoch", np.round(np.diff(marks), 2), "per million pieces", np.round(np.diff(marks) * 1e6 / len(labels)))

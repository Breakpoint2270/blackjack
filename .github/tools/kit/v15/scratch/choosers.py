import cv2, numpy as np, sys
folder = "/tmp/work/v15/shots/p15b/"
def cut(name, x0, y0, w, h):
    part = cv2.imread(folder + name + ".png")[y0 : y0 + h, x0 : x0 + w]
    return cv2.resize(part, (1140, 834), interpolation=cv2.INTER_AREA)
for shown, name in (("choose-2-dealer", "selector-2-dealer"), ("choose-3-my-cards", "selector-3-my-cards"), ("choose-2-dealer", "selector-2-dealer-suggested"), ("choose-3-my-cards", "selector-3-my-cards-suggested")):
    old = cv2.imread(f"docs/images/{shown}.png")
    best = min((np.abs(cut(name, x0, 0, 1900, 1390).astype(int) - old).mean(), x0) for x0 in range(320, 352, 2))
    print(shown, name, best)

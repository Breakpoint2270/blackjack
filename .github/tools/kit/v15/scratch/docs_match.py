"""Which picture of the preview is each picture in the documents, and do they still look the same?"""
import cv2, glob, os, sys, numpy as np
new = {os.path.basename(f): cv2.imread(f) for f in glob.glob(sys.argv[1] + "/*.png")}
for f in sorted(glob.glob("docs/images/*.png")):
    old = cv2.imread(f)
    best = []
    for name, picture in new.items():
        if picture.shape[1] < old.shape[1] or picture.shape[0] < old.shape[0]:
            # perhaps drawn smaller
            continue
        score = cv2.matchTemplate(picture, old, cv2.TM_SQDIFF)
        _, _, place, _ = cv2.minMaxLoc(score)
        x, y = place
        part = picture[y : y + old.shape[0], x : x + old.shape[1]]
        different = np.count_nonzero(np.abs(part.astype(int) - old).max(axis=2) > 24) / part[..., 0].size
        best.append((round(different, 4), name, place))
    best.sort()
    print(os.path.basename(f), old.shape[:2][::-1], best[:2])

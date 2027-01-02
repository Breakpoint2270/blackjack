"""Which font prints the ranks on the user's table? Best overlap of 2, 9 and A of the recording with every installed font."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2, numpy as np
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QFont, QColor, QPainterPath, QFontDatabase
app = QGuiApplication([])
f = cv2.imread("/tmp/work/v15/scratch/rec_10.png"); g = f.min(axis=2).astype(np.float32)
def cut(x0, x1, y0, y1):
    a = g[y0:y1, x0:x1]; m = (np.clip((235 - a) / 110, 0, 1)).astype(np.float32)
    ys, xs = np.where(m > 0.5); return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
got = {"2": cut(1150, 1194, 610, 662), "9": cut(1150, 1194, 870, 922), "A": cut(1259, 1310, 870, 922)}
print({k: v.shape for k, v in got.items()})
def glyph(ch, fam, w, shape):
    font = QFont(fam); font.setPixelSize(200); font.setWeight(QFont.Weight(w)); p = QPainterPath(); p.addText(0, 0, font, ch); r = p.boundingRect()
    if r.width() < 1: return None, 0
    img = QImage(round(r.width()) + 2, round(r.height()) + 2, QImage.Format.Format_Grayscale8); img.fill(QColor("black")); q = QPainter(img); q.setRenderHint(QPainter.RenderHint.Antialiasing); q.translate(1 - r.left(), 1 - r.top()); q.fillPath(p, QColor("white")); q.end()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[1:-1, 1:img.width() - 1].astype(np.float32) / 255
    return cv2.resize(a, shape[::-1], interpolation=cv2.INTER_AREA), r.width() / r.height()
out = []
for fam in QFontDatabase.families():
    for w in (700, 800, 900):
        s, asp = [], []
        for ch, m in got.items():
            a, ratio = glyph(ch, fam.split(" [")[0], w, m.shape)
            if a is None: break
            s.append(np.minimum(a, m).sum() / np.maximum(a, m).sum()); asp.append(ratio / (m.shape[1] / m.shape[0]))
        if len(s) == 3: out.append((round(float(np.mean(s)), 3), fam, w, [round(float(v), 3) for v in s], [round(float(v), 2) for v in asp]))
for o in sorted(out, reverse=True)[:12]: print(o)

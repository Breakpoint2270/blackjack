import os, sys; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2, numpy as np
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QFont, QColor, QPainterPath, QFontDatabase
app = QGuiApplication([])
rows = []
def row(family, weight, text="2 9 A J Q K 10 6 8 3 5"):
    img = QImage(1180, 90, QImage.Format.Format_RGB888); img.fill(QColor("white")); p = QPainter(img); p.setRenderHint(QPainter.RenderHint.Antialiasing)
    f = QFont(family); f.setPixelSize(61); f.setWeight(QFont.Weight(weight)); path = QPainterPath(); path.addText(10, 60, f, text); p.fillPath(path, QColor(150, 20, 40)); p.end()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(90, img.bytesPerLine())[:, :1180 * 3].reshape(90, 1180, 3)[:, :, ::-1].copy()
    cv2.putText(a, f"{family} {weight}", (760, 50), 0, 0.7, (0, 0, 0), 1); return a
for fam, w in (("Inter", 900), ("Inter", 800), ("Liberation Sans", 900), ("DejaVu Sans", 900), ("Nimbus Sans", 900), ("FreeSans", 900)): rows.append(row(fam, w))
f = cv2.imread("/tmp/work/v15/scratch/rec_10.png")
c = [f[608:662, 1146:1194], f[868:922, 1146:1194], f[868:922, 1256:1310]]
strip = np.full((90, 1180, 3), 255, np.uint8); x = 10
for k in c: strip[10:10 + k.shape[0], x:x + k.shape[1]] = k; x += k.shape[1] + 12
cv2.imwrite("/tmp/work/v15/scratch/font_cmp.png", np.vstack([strip, *rows]))

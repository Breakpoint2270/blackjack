"""Several pictures on one sheet: sheet.py OUT COLUMNS FILE..."""
import sys
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QColor
app = QGuiApplication([])
out, columns, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
pictures = [QImage(f) for f in files]
for p in pictures: p.setDevicePixelRatio(1)
w, h = max(p.width() for p in pictures), max(p.height() for p in pictures)
rows = -(-len(pictures) // columns)
sheet = QImage(columns * (w + 20) + 20, rows * (h + 20) + 20, QImage.Format.Format_RGB32)
sheet.fill(QColor("#8899aa"))
painter = QPainter(sheet)
for n, p in enumerate(pictures):
    painter.drawImage(20 + n % columns * (w + 20), 20 + n // columns * (h + 20), p)
painter.end()
sheet.save(out)
print(sheet.width(), sheet.height())

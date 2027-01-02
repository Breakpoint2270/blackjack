import sys, pickle, numpy as np, cv2
from blackjack_coach.vision import recogniser as R, familiar as F
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.interfaces import FACE_LABELS
frame, reader = pickle.load(open(sys.argv[1], "rb"))
x0, y0, x1, y1 = map(int, sys.argv[2:6])
fam = reader._familiar
print("ready", fam.ready, "print", fam._print, "paper", fam._paper, "card", fam._card)
print("pictures", {k: [(p.left, p.top, p.wide, p.high) for p in v] for k, v in fam._pictures.items()})
dark = darkness_image(frame)
reader._sheets.show(frame, dark)
c = fam._possible(dark, reader._sheets, fam._print)
print("possible corners", [p for p in c if x0 - 12 <= p[0] <= x1 and y0 - 12 <= p[1] <= y1], "of", len(c))
read = lambda shapes: reader._read(dark, shapes)
for x, y in [p for p in c if x0 - 12 <= p[0] <= x1 and y0 - 12 <= p[1] <= y1]:
    size = fam._print
    print((x, y), "is corner", F._is_corner(dark, x, y, F._moved(size.beside_edge, x, y), fam._paper, size.down, F._LOOSELY),
          "middle", F._in_the_middle_of_paper(dark, x, y, size, 243.0))
    find = fam._look_at(frame, dark, x, y, size, [], read)
    print("   look_at:", find and (find.label, round(find.chance, 3), find.symbol.box, round(find.score, 4)))
    for label, some in fam._pictures.items():
        likeness, box = max((F._find(dark, x, y, p) for p in some), key=lambda found: found[0])
        if likeness > 0.5: print("    like", label, round(float(likeness), 3), box, "reads", FACE_LABELS[int(read([(box, 243.0)])[1][0].argmax())], round(float(read([(box, 243.0)])[1][0].max()), 3))
    for box in fam._measured(dark, x, y, 243.0):
        ch = read([(box, 243.0)])[1][0]; print("    measured", box, FACE_LABELS[int(ch.argmax())], round(float(ch.max()), 3))
for s in reader._shapes(frame, len(frame)):
    b = s.symbol.box
    if x0 <= b.x < x1 and y0 <= b.y < y1: print("shape", b, FACE_LABELS[int(s.chances.argmax())], round(float(s.chances.max()), 3), "sure", s.symbol.sure, "face", s.symbol.face)
for box in [R.Rect(34, 344, 8, 16), R.Rect(33, 344, 9, 17), R.Rect(34, 343, 8, 17), R.Rect(33, 343, 10, 18)]:
    ch = read([(box, 243.0)])[1][0]; print("true box", box, FACE_LABELS[int(ch.argmax())], round(float(ch.max()), 3))

import sys, cv2
name, x, y, w, h, times, out = sys.argv[1], *map(int, sys.argv[2:7]), sys.argv[7]
p = cv2.imread(name)[y:y+h, x:x+w]
cv2.imwrite(out, cv2.resize(p, None, fx=times, fy=times, interpolation=cv2.INTER_NEAREST))

import sys, glob, re
import cv2
sys.path.insert(0, "/tmp/work/v15/finder")
from evidence import *
for name in sorted(glob.glob("/tmp/work/v15/finder/fails/*_look.png")):
    look = TableLook.from_png(open(name, "rb").read())
    m = measure(TableFinder(look), cv2.imread(name.replace("_look", "_screen")))
    print(name.split("/")[-1][:-9], None if m is None else {k: (round(float(v), 2) if k in ("wide", "high") else v) for k, v in m.items()})

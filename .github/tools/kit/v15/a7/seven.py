import importlib.util, sys, time
from tests.vision.test_finder import *
def load(path):
    spec = importlib.util.spec_from_file_location("blackjack_coach.vision.finder_x", path); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); return mod
old, new = load("/tmp/work/v15/a7/v0.py"), load("src/blackjack_coach/vision/finder.py")
cv2.setNumThreads(1)
for theme in THEMES:
    look = look_of(theme); line = []
    for times in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0, 1.25):
        picture, _ = table(theme, 9.0, times)
        shown, (high, wide) = page_of_text(*SCREEN), picture.shape[:2]
        shown[200:200+high, 600:600+wide] = picture
        marks = ""
        for mod in (old, new):
            got = mod.TableFinder(look).find(shown)
            marks += "0" if got is None else "+" if off(got, Rect(600, 200, wide, high)) <= 3 else "!"
        line.append(f"{times}:{marks}")
    print(theme, *line, flush=True)

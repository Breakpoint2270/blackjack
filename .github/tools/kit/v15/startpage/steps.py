"""Where does the time of one picture go?   python steps.py RECORD.json SEED SEATS FROM TO"""
import json, sys, time
from collections import defaultdict
import cv2
exec(open("/tmp/work/v15/startpage/again.py").read().split("n = 0\nimport time")[0])
spent, calls, stack = defaultdict(float), defaultdict(int), []
on = [False]
def wrap(owner, name, label):
    f = getattr(owner, name)
    def g(*a, **k):
        if not on[0]: return f(*a, **k)
        stack.append(0.0); b = time.perf_counter()
        try: return f(*a, **k)
        finally:
            d = time.perf_counter() - b; inner = stack.pop(); spent[label] += d - inner; calls[label] += 1
            if stack: stack[-1] += d
    setattr(owner, name, g)
import blackjack_coach.vision.watcher as W_, blackjack_coach.vision.recogniser as R, blackjack_coach.vision.symbols as S, blackjack_coach.vision.corners as C, blackjack_coach.vision.familiar as F, blackjack_coach.vision.memory as M, blackjack_coach.vision.reader as RD
from blackjack_coach.vision import network as N, patches as P
wrap(W_.CardReader, "observe", "observe: rest"); wrap(W_.ShuffleSpotter, "look", "shuffles.look"); wrap(W_.Tracker, "update", "tracker.update: rest"); wrap(W_.Totals, "look", "totals.look")
wrap(M.TableMemory, "remember", "memory.remember"); wrap(M.TableMemory, "laid_over", "memory.laid_over")
for mod in (R, RD):
    for name in ("symbols_on_paper", "darkness_image", "cut_patches"):
        if hasattr(mod, name): wrap(mod, name, name)
wrap(W_, "alike", "alike"); wrap(W_, "piece_of", "piece_of")
for n in [n for n in dir(R) if callable(getattr(R, n)) and getattr(getattr(R, n), "__module__", "").endswith((".corners", ".familiar", ".network", ".tens", ".suits", ".taught", ".ranks", ".rows", ".pieces"))]:
    if isinstance(getattr(R, n), type): continue
    wrap(R, n, n)
k = 0
for r in rows:
    played = r[1]; line.advance(played); frame = s.frame(played).copy()
    on[0] = lo <= played <= hi; k += on[0]
    a = time.perf_counter(); stack.append(0.0); w.process(frame, r[0], ()); inner = stack.pop()
    if on[0]: spent["process: rest"] += time.perf_counter() - a - inner; calls["process: rest"] += 1
print(k, "pictures, ms per picture:", round(sum(spent.values()) / k * 1000, 1))
for name, v in sorted(spent.items(), key=lambda x: -x[1])[:26]: print(f"{v / k * 1000:7.1f} ms  {calls[name] / k:6.1f} calls  {name}")

"""How long does one picture take?   python speed.py RECORD.json SEED SEATS FROM TO [REPEAT]   (the watcher sees all earlier pictures first)"""
import json, sys, time, statistics
import cv2
exec(open("/tmp/work/v15/startpage/again.py").read().split("n = 0\nimport time")[0])
took = []
for r in rows:
    played = r[1]; line.advance(played); frame = s.frame(played).copy()
    a = time.perf_counter(); w.process(frame, r[0], ()); b = time.perf_counter() - a
    if lo <= played <= hi: took.append(b)
import blackjack_coach
print(blackjack_coach.__version__, len(took), "pictures, median", round(statistics.median(took) * 1000), "ms, mean", round(statistics.mean(took) * 1000), "longest", round(max(took) * 1000))

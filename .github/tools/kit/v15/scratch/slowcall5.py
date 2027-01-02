"""Where the time goes in the slow pictures of a game: slowprof.py SEED SEATS WxH ROUNDS ABOVE_MS LINES [SORT]"""
import sys, time, cProfile, pstats
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
seed, seats, size, rounds, above, lines = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
process = asliv.mc.TableWatcher.process
kept, times = [], []
def profiled(self, frame, t, *a):
    p = cProfile.Profile(); s = time.thread_time(); p.enable()
    out = process(self, frame, t, *a)
    p.disable(); d = (time.thread_time() - s) * 1000
    times.append(d)
    if d > above: kept.append(p)
    return out
asliv.mc.TableWatcher.process = profiled
asliv.play(seed, seats, size, rounds, -5)
print(len(times), "pictures,", len(kept), "slow ones of together", round(sum(t for t in times if t > above)), "ms")
s = pstats.Stats(kept[0])
for p in kept[1:]: s.add(p)
s.sort_stats("tottime").print_callers("resize|connectedComponentsWithStats|findContours|method .split|{split}")

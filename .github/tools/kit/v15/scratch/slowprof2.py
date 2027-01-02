"""Where the time goes inside one function, in the slow pictures of a game:
slowprof2.py SEED SEATS WxH ROUNDS ABOVE_MS LINES FUNCTION (callees of it, by cumulative time)"""
import sys, time, cProfile, pstats, io, re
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
asliv.play(seed, seats, size, rounds, 0)
print(len(times), "pictures,", len(kept), "slow ones of together", round(sum(t for t in times if t > above)), "ms")
s = pstats.Stats(kept[0])
for p in kept[1:]: s.add(p)
n = len(kept)
stats = s.stats  # (file, line, name) -> cc, nc, tt, ct, callers
def under(name):
    """Time below a function, by following callers (shares of shared helpers go by cumulative time)."""
    roots = [k for k in stats if k[2] == name or f"{k[0].split('/')[-1]}:{k[2]}" == name]
    share = {k: 1.0 for k in roots}
    order = [*roots]; seen = set(roots)
    # fixed point over the call graph: the share of each function's time that is spent below the root
    for _ in range(40):
        new = dict(share); change = 0
        for k, (cc, nc, tt, ct, callers) in stats.items():
            if k in roots or ct <= 0: continue
            v = sum(share.get(c, 0) * cv[3] for c, cv in callers.items()); total = sum(cv[3] for cv in callers.values())
            x = v / total if total else 0
            change = max(change, abs(x - share.get(k, 0))); new[k] = x
        share = new
        if change < 1e-4: break
    return roots, share
for name in sys.argv[7].split(","):
    roots, share = under(name)
    print(f"\n{name}: {1000 * sum(stats[k][3] for k in roots) / n:.1f} ms per slow picture, {sum(stats[k][1] for k in roots) / n:.1f} calls; below it, ms per picture, own / with callees, calls:")
    rows = sorted(((v[2] * share.get(k, 0), v[3] * share.get(k, 0), v[1] * share.get(k, 0), k) for k, v in stats.items() if share.get(k, 0) > 0.001), reverse=True, key=lambda r: r[1])
    for own, cum, calls, k in rows[:lines]:
        print(f"   {1000 * own / n:7.2f} {1000 * cum / n:7.2f} {calls / n:8.1f}  {re.sub('.*/', '', k[0])}:{k[1]} {k[2]}")

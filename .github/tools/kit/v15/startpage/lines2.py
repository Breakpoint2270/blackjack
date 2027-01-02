import sys, time
exec(open("/tmp/work/v15/startpage/lines.py").read().split("def timed(f")[0])
from collections import defaultdict
spent, calls, stack = defaultdict(float), defaultdict(int), []
def wrap(owner, name):
    f = getattr(owner, name)
    def g(*a, **k):
        stack.append(0.0); b = time.perf_counter()
        try: return f(*a, **k)
        finally:
            d = time.perf_counter() - b; inner = stack.pop(); spent[name] += d - inner; calls[name] += 1
            if stack: stack[-1] += d
    setattr(owner, name, g)
for n in ("symbols_on_paper", "_spots_and_paper", "_outlines", "_cut_from_edges", "_filled_corners", "_notches_in_straight_edges", "_gaps_in_outermost_edges", "_notches_in_round_corners", "_beside_pictures", "_in_the_middle", "_like_any", "_inside_any", "_is_solid", "_tens", "_tens_that_touch", "_paper_brightness", "_where_paper_is", "_ink_around"): wrap(S, n)
for dark in pics:
    for _ in range(3): S.symbols_on_paper(dark)
k = 3 * len(pics)
print(f"{sum(spent.values()) / k * 1000:.1f} ms")
for n, v in sorted(spent.items(), key=lambda x: -x[1]): print(f"{v / k * 1000:7.2f} ms {calls[n] / k:5.1f} calls  {n}")

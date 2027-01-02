"""What the tracker thinks of its readings in some pictures: spy_at.py SEED SEATS WxH ROUNDS FACTOR THEME FROM TO"""
import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
from blackjack_coach.vision import tracker as tm
seed, seats, size, rounds, factor, theme, first, last = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6], float(sys.argv[7]), float(sys.argv[8])
T = tm.Tracker
now = [0.0]
def show(r): return f"{r.latest.label}@{r.latest.box.x},{r.latest.box.y} n{r.lately.n} p{r.pictures} miss{r.missed} since{r.since:.2f} until{r.until:.2f} app{r.appeared:.2f} flown{r.flown}{' leaving#'+str(r.leaving.id) if r.leaving else ''}{' doubts#'+str(r.doubts.id) if r.doubts else ''}"
up = T.update
def update(self, seen, *a, **k):
    now[0] = seen.t
    out = up(self, seen, *a, **k)
    if first <= seen.t <= last:
        print(f"{seen.t:6.2f} readings: " + " | ".join(show(r) for r in self._readings))
        for e in out: print("        ", type(e).__name__, getattr(e, "label", ""), getattr(e, "card_id", ""))
    return out
T.update = update
for name in ("_is_ready", "_is_leaving", "_lone_moves", "_take_back_the_unarrived", "_was_pushed_aside", "_carried_along", "_has_closed_up_for"):
    def wrap(old, name):
        def f(self, *a, **k):
            out = old(self, *a, **k)
            if first <= now[0] <= last and out and out != ([], []) and out != ({}, []):
                def s(x):
                    if isinstance(x, tm._Reading): return f"<{x.latest.label}@{x.latest.box.x}>"
                    if isinstance(x, tm._Card): return f"#{x.id}{x.label}"
                    if isinstance(x, dict): return "{" + ", ".join(f"{s(a)}: {s(b)}" for a, b in x.items()) + "}"
                    if isinstance(x, (list, tuple)): return "[" + ", ".join(map(s, x)) + "]"
                    return str(x)[:60]
                print(f"   {now[0]:6.2f} {name}", " ".join(s(x) for x in a[:2])[:200], "->", s(out)[:200])
            return out
        return f
    setattr(T, name, wrap(getattr(T, name), name))
asliv.play(seed, seats, size, rounds, factor, theme)

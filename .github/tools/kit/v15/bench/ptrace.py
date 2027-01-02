"""ptrace.py FROM TO ZONE(other|player|dealer) [SPY names,] -- arguments of replay_pixels: what the tracker holds after each picture of a replay."""
import sys, os
since, until, zone, spies = float(sys.argv.pop(1)), float(sys.argv.pop(1)), sys.argv.pop(1), sys.argv.pop(1)
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from blackjack_coach.vision.tracker import Tracker
update = Tracker.update
on = [False]
def keep(z): return zone == "all" or z.value == zone
def text(h): return f"{h.zone.value[0]}[" + " ".join(f"{c.label}@{c.box.x}{'~' + str(c.hidden) if c.hidden else ''}{'u' if c.under else ''}{'b' if c.buried else ''}" for c in h.cards) + "]"
def noisy(self, seen, *rest):
    on[0] = since <= seen.t <= until
    if on[0]: print(f"{seen.t:.2f} " + " ".join(f"{c.label}@{c.box.x},{c.box.y}({c.confidence:.2f})" for c in sorted(seen.cards, key=lambda c: c.box.x) if keep(c.zone)))
    events = update(self, seen, *rest)
    if on[0]:
        hands = [text(h) for h in self._hands if keep(h.zone)] + ["left" + text(h) for h in self._leftovers if keep(h.zone)]
        reads = [f"{r.latest.label}@{r.latest.box.x},{r.latest.box.y}x{r.pictures}f{r.flown}{'m' if r.missed else ''}{'L' if r.leaving else ''}" for r in self._readings if keep(r.latest.zone)]
        print("      ", *hands, "|", *reads, "=> " + " ".join(f"{type(e).__name__}:{getattr(e, 'label', '')}:{getattr(getattr(e, 'zone', None), 'value', '')}" for e in events) if events else "")
    return events
Tracker.update = noisy
def spy(name):
    old = getattr(Tracker, name)
    def new(self, *a, **k):
        r = old(self, *a, **k)
        if on[0]:
            if name.startswith("_find") and name != "_find_closed_up" and keep(a[0].zone):
                out = a[1]; print("          ", name, {f"{c.label}{c.id}@{c.box.x}": d.box.x for c, d in out.seen.items() if c in a[0].cards}, "doubted", {f"{c.label}@{c.box.x}": f"{d.label}@{d.box.x}" for c, d in out.doubted.items()})
            elif name == "_find_closed_up": print("          ", name, {f"{c.label}{c.id}@{c.box.x}": d.box.x for c, d in a[0].seen.items() if keep(c.zone)})
            elif name == "_lone_moves" and (r[0] or r[1]): print("          ", name, {f"{c.label}{c.id}@{c.box.x}": q.latest.box.x for c, q in r[0].items()}, "unclear", [f"{q.latest.label}@{q.latest.box.x}" for q in r[1]])
            elif not name.startswith("_find") and name != "_lone_moves": print("          ", name, r if isinstance(r, (bool, int, float, type(None))) else str(r)[:200])
        return r
    setattr(Tracker, name, new)
for n in filter(None, spies.split(",")): spy(n)
import runpy
sys.argv[0] = "/tmp/work/review15/a/scripts/" + os.environ.get("SCRIPT", "replay_pixels.py")
runpy.run_path(sys.argv[0], run_name="__main__")

import sys
sys.path.insert(0, ".")
import importlib
m = importlib.import_module("tests.vision.test_watcher")
from blackjack_coach.vision import tracker as tk
new = int(sys.argv[1]); first, last = float(sys.argv[2]), float(sys.argv[3]); show = m.Show(); T = show.watcher._tracker; on = [False]; depth = [0]
def short(a):
    if isinstance(a, tk._Card): return f"{a.label}@{a.box.x}"
    if isinstance(a, tk._Reading): return f"r{a.latest.label}@{a.latest.box.x}"
    if hasattr(a, "label") and hasattr(a, "box"): return f"d{a.label}@{a.box.x}"
    if isinstance(a, dict): return "{" + ", ".join(f"{short(k)}: {short(v)}" for k, v in list(a.items())[:6]) + "}"
    if isinstance(a, (list, tuple, set)): return "[" + ", ".join(short(x) for x in list(a)[:6]) + "]"
    if callable(a): return "fn"
    return str(a)[:60]
for name, f in list(vars(tk.Tracker).items()):
    if callable(f) and not isinstance(f, (staticmethod, classmethod)) and not name.startswith("__") and name not in ("known",):
        def wrap(f=f, name=name):
            def g(self, *a, **k):
                depth[0] += 1; out = f(self, *a, **k); depth[0] -= 1
                if on[0]: print("  " * depth[0] + name, " ".join(short(x) for x in a)[:150], "->", short(out)[:140])
                return out
            return g
        try: setattr(tk.Tracker, name, wrap())
        except Exception: pass
show.show(m.Felt()); show.show(m.Felt().card("5h", 300, 380))
for old, n in ((298, 2), (290, 1), (300 - (new - 300) // 2, 4)):
    for _ in range(n):
        on[0] = first <= show.t + 1 / 15 <= last
        if on[0]: print(f"=== {show.t + 1/15:.2f}")
        ev = show.show(m.Felt().card("5h", old, 380).card("2c", new, 380), 1 / 15)

"""events_diff.py OLD.pkl NEW.pkl"""
import re, sys, pickle
a, b = (pickle.load(open(f, "rb")) for f in sys.argv[1:3])
plain = lambda e: re.sub(r", place=(None|Rect\([^)]*\))", "", e)  # new in 1.5
bad = 0
for j in a:
    x, y = ((list(map(plain, g[j][0])), *g[j][1:]) for g in (a, b))
    same = x[0] == y[0]
    print(j, len(x[0]), "events", "the same" if same else "DIFFERENT", "missed", x[1], "->", y[1], "too many", x[2], "->", y[2], f"mean {sum(x[3]) / len(x[3]):.1f} -> {sum(y[3]) / len(y[3]):.1f} ms, slowest tenth {sum(sorted(x[3])[-len(x[3]) // 10:]) / (len(x[3]) // 10 + 1):.0f} -> {sum(sorted(y[3])[-len(y[3]) // 10:]) / (len(y[3]) // 10 + 1):.0f} ms")
    if not same:
        bad += 1
        only_old, only_new = [e for e in x[0] if e not in y[0]], [e for e in y[0] if e not in x[0]]
        for e in only_old[:4]: print("     old:", e[:200])
        for e in only_new[:4]: print("     new:", e[:200])
print("games with other events:", bad, "of", len(a))

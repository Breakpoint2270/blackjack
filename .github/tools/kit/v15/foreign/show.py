import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
import collections
f = [r for r in rows if r["kind"] == "foreign"]; d = [r for r in rows if r["kind"] == "dark"]
print("foreign", len(f), "dark", len(d))
print("foreign taken by in_place (plain>=.2):", sum(r["plain"] >= .2 for r in f), "faint>=.4:", sum(r["faint"] >= .4 for r in f), "plain>=.1:", sum(r["plain"] >= .1 for r in f), "colour>=.8:", sum(r["col"] >= .8 for r in f))
def share(p): return p[0] / max(1, p[1])
for name, rs in (("foreign", f), ("dark", d)):
    c = collections.Counter(round(share(r["fp"]), 1) for r in rs); print(name, "faint parts share", sorted(c.items()))
    c = collections.Counter(r["fp"][0] for r in rs); print(name, "faint parts number", sorted(c.items()))
print("foreign, highest by parts:", sorted(((round(share(r["fp"]), 2), r["fp"], r["faint"], r["plain"], r["col"], r["fcol"], r["a"], r["b"]) for r in f), reverse=True)[:12])
print("dark, lowest by parts:", sorted(((round(share(r["fp"]), 2), r["fp"], r["faint"], r["fcol"], r["box"], r["d"], r["a"]) for r in d))[:25])
print("dark with faint<.4:", sum(r["faint"] < .4 for r in d))
print("foreign with faint >=.4:", sorted(((r["fp"], r["faint"], r["fcol"]) for r in f if r["faint"] >= .4), reverse=True)[:30])

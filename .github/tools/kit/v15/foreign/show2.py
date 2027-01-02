import json, sys, glob
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
by = {k: [r for r in rows if r["kind"] == k] for k in ("foreign", "dark", "window")}
print({k: len(v) for k, v in by.items()})
F, D, Wi = by["foreign"], by["dark"], by["window"]
def q(vals): vals = sorted(vals); n = len(vals); return [round(vals[int(p * (n - 1))], 2) for p in (0, .01, .02, .05, .1, .25, .5, .75, .9, .95, .98, .99, 1)] if n else []
print("rf foreign with faint>=.4:", sorted((r["rf"], r["faint"], r["fp"], r["a"], r["b"]) for r in F if r["faint"] >= .4)[::-1][:12])
print("rf dark with faint>=.4:", q([r["rf"][0] for r in D if r["faint"] >= .4]), "squares", q([r["rf"][1] for r in D if r["faint"] >= .4]))
print("rf foreign all with n>=4, highest:", sorted((r["rf"][0], r["rf"][1], r["faint"], r["a"], r["b"]) for r in F)[::-1][:12])
print("rp foreign with plain>=.1:", sorted((r["rp"], r["plain"], r["pp"], r["col"], r["a"], r["b"]) for r in F if r["plain"] >= .1)[::-1][:16], len([1 for r in F if r["plain"] >= .1]))
print("rp window with .1<=plain<.2:", q([r["rp"][0] for r in Wi if .1 <= r["plain"] < .2]), "squares", q([r["rp"][1] for r in Wi if .1 <= r["plain"] < .2]), "parts", q([r["pp"][0] for r in Wi if .1 <= r["plain"] < .2]))
print("windows: plain<.1:", sum(r["plain"] < .1 for r in Wi), " .1-.2:", sum(.1 <= r["plain"] < .2 for r in Wi), " >=.2", sum(r["plain"] >= .2 for r in Wi))
print("windows plain<.1: squares", q([r["rp"][1] for r in Wi if r["plain"] < .1]), "rp", q([r["rp"][0] for r in Wi if r["plain"] < .1 and r["rp"][1] >= 4]))

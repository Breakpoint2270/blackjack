import json, sys
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
F, D, W = ([r for r in rows if r["kind"] == k] for k in ("foreign", "dark", "window"))
def table(name, rs, key, limits):
    print(f"{name:34}", " ".join(f"{l}: {sum(r[key][0] >= l for r in rs):4}/{sum(r[key][1] >= l for r in rs):4}" for l in limits), "of", len(rs))
print("number with at least that share: as now / with colours")
for name, rs in (("foreign", F), ("mine under windows 50-95%", W)): table(name + " plain", rs, "p", (.05, .08, .1, .15, .2, .3))
for name, rs in (("foreign", F), ("mine darkened + box", D)): table(name + " faint", rs, "f", (.2, .25, .3, .35, .4, .5))
print("foreign plain with colours, highest:", sorted((r["p"][1], r["p"][0], r["col"], r["a"], r["b"]) for r in F)[::-1][:14])
print("foreign faint with colours, highest:", sorted((r["f"][1], r["f"][0], r["f"][2], r["col"], r["a"], r["b"]) for r in F)[::-1][:12])
print("mine darkened that fall below .4 only with colours:", [(r["f"], r["d"], r["box"], r["a"]) for r in D if r["f"][0] >= .4 > r["f"][1]][:12])
print("mine under windows that fall below .1 only with colours:", [(r["p"], r["box"], r["a"]) for r in W if r["p"][0] >= .1 > r["p"][1]][:14])

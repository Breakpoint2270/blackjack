import json, sys
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
kinds = list(dict.fromkeys(r["kind"] for r in rows))
def q(v): v = sorted(v); n = len(v); return " ".join(f"{v[int(p * (n - 1))]:.2f}" for p in (0, .03, .1, .25, .5, .75, .9, .97, 1))
for kind in kinds:
    rs = [r for r in rows if r["kind"] == kind]
    print(f"{kind:8} {len(rs):4} plain {q([r['plain'] for r in rs])} | faint {q([r['faint'] for r in rs])} | either {q([r['either'] for r in rs])} | parts {q([r['parts'][0] / max(1, r['parts'][1]) for r in rs])}")
F = [r for r in rows if r["kind"] == "foreign"]
for l in (.5, .55, .6, .65, .7): print(l, "foreign faint", sum(r["faint"] >= l for r in F), "either", sum(r["either"] >= l for r in F), "| mine faint", {k: sum(r["faint"] >= l for r in rows if r["kind"] == k) for k in kinds[1:]})
print("highest foreign:", sorted((r["faint"], r["either"], r["parts"], r["col"], r["a"], r["b"]) for r in F)[::-1][:8])

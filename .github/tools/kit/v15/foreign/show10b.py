import json, glob
rows = [json.loads(l) for p in sorted(glob.glob("/tmp/work/v15/foreign/m7/10[tr]*.jsonl")) if "try" not in p for l in open(p)]
whole = {}
for r in rows:
    if r["kind"] == "mine" and r["shape"]: whole[r["seed"], r["age"]] = max(r["n"], whole.get((r["seed"], r["age"]), 0))
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else None
for kind in ("mine", "cut", "foreign"):
    for ages in ((0,), (5,), (15, 30, 60)):
        f = [r for r in rows if r["kind"] == kind and r["age"] in ages and r["found"] and (r["seed"], r["age"]) in whole]
        for name, of in (("there+bare", lambda r: r["bare"] / max(1, r["bare"] + r["there"])), ("all visible", lambda r: r["bare"] / max(1, r["n"])), ("all known", lambda r: r["bare"] / whole[r["seed"], r["age"]])):
            v = sorted(round(of(r), 3) for r in f)
            print(f"{kind:8s} {ages[0]:2d} s, of {name:12s} n {len(v):3d}: min {q(v, 0)} 10% {q(v, .1)} 25% {q(v, .25)} 50% {q(v, .5)} 75% {q(v, .75)} 90% {q(v, .9)} 95% {q(v, .95)} 98% {q(v, .98)} max {q(v, 1)}")

import json, glob, collections
rows = [json.loads(l) for p in sorted(glob.glob("/tmp/work/v15/foreign/m7/10[tr]*.jsonl")) if "try" not in p for l in open(p)]
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else None
for kind in ("mine", "cut", "foreign"):
    for age in (0, 5, 15, 30, 60):
        some = [r for r in rows if r["kind"] == kind and r["age"] == age]; f = [r for r in some if r["found"]]
        share = sorted(round(r["bare"] / max(1, r["bare"] + r["there"]), 3) for r in f); gone = collections.Counter(r["gone"] for r in f); right = sorted(r["right"] for r in f)
        ratio = sorted(round(r["gone"] / max(1, r["gone"] + r["right"]), 2) for r in f)
        print(f"{kind:8s} {age:2d} s: {len(f):3d} of {len(some):3d}; bare 50% {q(share, .5)} 75% {q(share, .75)} 90% {q(share, .9)} 95% {q(share, .95)} 98% {q(share, .98)} max {q(share, 1)} min {q(share, 0)} 5% {q(share, .05)} 10% {q(share, .1)}; parts gone/(gone+right): 50% {q(ratio, .5)} 90% {q(ratio, .9)} 95% {q(ratio, .95)} max {q(ratio, 1)} min {q(ratio, 0)} 10% {q(ratio, .1)}")

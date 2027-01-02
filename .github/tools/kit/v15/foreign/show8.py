import json, sys
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else None
for name, files in (("trainer", ["8t1", "8t2"]), ("made-up", ["8r1", "8r2"])):
    rows = []
    for f in files:
        try: rows += [json.loads(l) for l in open(f"/tmp/work/v15/foreign/m7/{f}.jsonl")]
        except FileNotFoundError: pass
    print(name)
    for kind, z in (("mine", 1.0), ("mine", 0.8), ("mine", 1.25), ("message", 1.0), ("dark message", 1.0), ("window", 1.0), ("foreign", 1.0), ("foreign", 0.8), ("foreign", 1.25)):
        some = [r for r in rows if r["kind"] == kind and r["zoom"] == z]; found = [r for r in some if r["found"]]
        share = sorted(r["share"] for r in found); line = f"  {kind:12s} x{z:4}: {len(found):3d} of {len(some)} found; share {q(share, 0)} {q(share, .05)} {q(share, .5)} {q(share, .95)} {q(share, 1)}"
        for key in ("bare21_10", "bare21_20", "bare41_20"):
            v = sorted(round(r[key] / max(1e-9, r["share"] + r[key]), 3) for r in found); line += f" | {key} {q(v, 0)} {q(v, .05)} {q(v, .5)} {q(v, .95)} {q(v, 1)}"
        print(line)

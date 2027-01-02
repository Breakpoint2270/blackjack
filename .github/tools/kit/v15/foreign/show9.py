import json, sys
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else None
for name, files in (("trainer", ["9t1", "9t2"]), ("made-up", ["9r1", "9r2"])):
    rows = []
    for f in files:
        try: rows += [json.loads(l) for l in open(f"/tmp/work/v15/foreign/m7/{f}.jsonl")]
        except FileNotFoundError: pass
    print(name)
    for kind, z in (("other cards", 1.0), ("no cards", 1.0), ("foreign", 1.0)):
        some = [r for r in rows if r["kind"] == kind and r["zoom"] == z]; found = [r for r in some if r["found"]]
        share = sorted(r["share"] for r in found); line = f"  {kind:12s} x{z:4}: {len(found):3d} of {len(some)} found; share {q(share, 0)} {q(share, .05)} {q(share, .5)} {q(share, .95)} {q(share, 1)}"
        for key in ("bare21_10", "bare21_20", "bare41_20"):
            v = sorted(round(r[key] / max(1e-9, r["share"] + r[key]), 3) for r in found); line += f" | {key} {q(v, 0)} {q(v, .05)} {q(v, .5)} {q(v, .95)} {q(v, 1)}"
        print(line)

import json, sys, collections
for name, files in (("trainer", ["t1", "t2"]), ("made-up", ["r1", "r2"])):
    rows = [json.loads(l) for f in files for l in open(f"/tmp/work/v15/foreign/m7/{f}.jsonl")]
    print(name, "no print", sum(r["kind"] == "no print" for r in rows))
    for kind in ("mine", "foreign"):
        for times in (1.0, 0.8):
            some = [r for r in rows if r["kind"] == kind and r["times"] == times]
            found = [r for r in some if r["place"]]
            right = [r for r in found if abs(r["place"][0] - 200) <= 4 and abs(r["place"][1] - 120) <= 4 and abs(r["found_times"] - times) < 0.01]
            shares = sorted(r["share"] for r in found)
            q = lambda p: shares[min(len(shares) - 1, int(p * len(shares)))] if shares else None
            print(f"  {kind:8s} x{times}: {len(some)} pictures, found {len(found)} (at its place {len(right)}), exact {sum(r['exact'] for r in some)}, in place {sum(bool(r['in_place']) for r in some)}; share of print where found: least {q(0)}, 5% {q(0.05)}, half {q(0.5)}, 95% {q(0.95)}, most {q(1)}; all over {sum(bool(r.get('all_over')) for r in found)}")

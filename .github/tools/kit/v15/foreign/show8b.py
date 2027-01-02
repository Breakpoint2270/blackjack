import json, glob
rows = [json.loads(l) for p in sorted(glob.glob("/tmp/work/v15/foreign/m7/8[tr]*.jsonl")) if "try" not in p for l in open(p)]
for name, kinds in (("foreign", ("foreign",)), ("mine", ("mine",)), ("with a message", ("message", "dark message")), ("half covered", ("window",))):
    v = sorted(r["bare41_20"] for r in rows if r["kind"] in kinds and r["found"])
    print(name, len(v), "min", v[0], "max", v[-1], {lim: f"{sum(x > lim for x in v) / len(v):.0%}" for lim in (0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25)})

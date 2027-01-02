import pickle, sys
n = pickle.load(open(sys.argv[1], "rb")); t0 = n["look"][0][0]
start, end = float(sys.argv[2]), float(sys.argv[3])
rows = [(f["mono"], "FACT " + str({k: v for k, v in f.items() if k not in ("mono",)})[:170]) for f in n["facts"] if f["type"] != "window"]
for a, d, c, (t, cards, events) in n["look"]:
    rows.append((t, f"look at picture of {t - t0:7.2f} began {a - t0:7.2f} took {1000 * d:4.0f} ms ({1000 * c:4.0f} cpu) " + " ".join(f"{l}{z[0]}{'~' if s else ''}@{b[0]},{b[1]}h{b[3]}({p})" for l, b, p, z, s in cards)))
    for e in events: rows.append((a + d, "   EVENT " + e))
for a, d, c, out in n["follow"]:
    if d > 0.02: rows.append((a, f"follow took {1000 * d:4.0f} ms"))
for t, s in sorted(rows, key=lambda r: r[0]):
    if start <= t - t0 <= end: print(f"{t - t0:7.2f} {s}"[:int(sys.argv[4]) if len(sys.argv) > 4 else 330])

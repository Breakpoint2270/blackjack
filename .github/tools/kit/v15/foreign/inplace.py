"""For the foreign games on the same felt that pass as 'in place': how much of the print is there, against my own table?"""
import sys, json
src = open("/tmp/work/v15/foreign/measure7.py").read().split("with open(out")[0]
args, sys.argv = sys.argv[1:], ["x", "/dev/null", "0", "0"]
exec(src)
rows = [json.loads(l) for f in ("r1", "r2") for l in open(f"/tmp/work/v15/foreign/m7/{f}.jsonl")]
bad = [r["seed"] for r in rows if r["kind"] == "foreign" and r["times"] == 1.0 and r["in_place"]]
for seed in bad:
    rng = random.Random(seed); w, h = 1000, 640
    scene = make(seed, seats=rng.randrange(3), size=(w, h), look=random_look(seed, seats=2), rounds=3, decision_delay=1.0)
    empty = scene.frame(0.0).copy(); mine = dealt(scene); t = scene.look.table
    m = M.TableMemory(M.TableLook(empty, np.ones((h, w), bool)))
    other = rng.randrange(10**6); seats = rng.randrange(3); look = random_look(other, seats=seats)
    look = replace(look, table=replace(look.table, felt=t.felt, felt_edge=t.felt_edge, texture=t.texture, rail=t.rail))
    foreign = dealt(make(other, seats=seats, size=(w, h), look=look, rounds=3, decision_delay=1.0)); hid = np.zeros((h, w), bool); k = m._print
    def nums(p): g = M._grey(p); c = k.details.compare(g, hid); return f"enough {k.enough} there {k.there(p, g, hid):.2f} plain {c.share:.2f} parts {c.parts} coloured {k.coloured(p, hid):.2f}"
    print(seed, other, "| mine", nums(mine), "| foreign", nums(foreign), flush=True)

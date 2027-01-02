#!/bin/bash
# show.sh NAME [OTHER]: one line for each kind; with OTHER both next to each other
cd /tmp/work/v15/bench
python3 - "$@" <<'P'
import re, sys, glob, os
def load(name):
    out = {}
    for f in glob.glob(f"/tmp/work/v15/bench/{name}/*.txt"):
        last = [l for l in open(f).read().splitlines() if " games, " in l]
        k = os.path.basename(f)[:-4]
        if not last: out[k] = ("?", {}); continue
        m = re.search(r"(\d+) games, (\d+) cards.*?right: (\{.*?\}) missed: (\{.*?\})", last[-1])
        out[k] = (int(m[2]), eval(m[3]), eval(m[4]))
    return out
sets = [load(n) for n in sys.argv[1:]]
order = "normal_a normal_b normal_c normal_d speed05 speed18 speed25 tired fps7 fps4 stop25 stop60 still rnd_normal rnd_tired rnd_fps5 rnd_stop40".split()
tot = [dict() for _ in sets]
for k in order:
    print(f"{k:10s}", " || ".join(f"{s[k][0]} cards {s[k][1]}" + (f" own missed {sum(v for w, v in s[k][2].items() if not w.startswith('other'))}" if len(s[k]) > 2 and s[k][2] else "") if k in s else "-" for s in sets))
    for t, s in zip(tot, sets):
        if k in s:
            for w, v in s[k][1].items(): t[w] = t.get(w, 0) + v
            if len(s[k]) > 2: t["own missed"] = t.get("own missed", 0) + sum(v for w, v in s[k][2].items() if not w.startswith("other"))
print("total     ", " || ".join(str(t) for t in tot))
P

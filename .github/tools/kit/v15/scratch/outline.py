"""How often the outline of a small card is as high as that of my cards, in the recorded readings of the trainer's table."""
import glob, pickle
from collections import Counter
from statistics import median
n = Counter(); examples = []
for f in sorted(glob.glob("/tmp/work/v15/speed/olds/*.pkl")):
    for game, (seen, _) in pickle.load(open(f, "rb")).items():
        if ":trainer:" not in game: continue
        cards = [c for p in seen for c in p if c[3] != "dealer" and not c[4]]
        ranks = sorted(c[1][3] for c in cards if c[0] not in "JQ")
        mine = ranks[int(0.95 * len(ranks))]
        faces = [c[5][3] for c in cards if c[1][3] >= 0.95 * mine and c[0] not in "JQ"]
        full = median(faces)
        for i, p in enumerate(seen):
            for c in p:
                if c[3] == "dealer" or c[4]: continue
                small = c[1][3] < 0.83 * mine
                kind = "small" if small else "mine"
                share = c[5][3] / full
                n[kind] += 1
                if small and share >= 0.9: n["small, outline large"] += 1; examples.append((game, i, c, full))
                if not small and c[0] not in "JQ" and share < 0.9: n["mine, outline low"] += 1
                if small and c[0] in ("2", "10"):
                    n["small 2 or 10"] += 1
                    if share >= 0.9: n["small 2 or 10, outline large"] += 1
print(n)
for e in examples[:12]: print(e)

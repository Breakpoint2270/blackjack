"""Which cards of a trace were not counted: missed.py TRACE. Compares by rank and time: each card that lay there is given the first event of its rank and zone after it."""
import re, sys
lines = open(sys.argv[1]).read().splitlines()
lay = [(int(m[1]), m[2]) for m in (re.match(r"\s*lay there (\d+) (.*)", l) for l in lines) if m]
lay = [(n, eval(d)) for n, d in lay]
seen = []
for l in lines:
    m = re.match(r"\s*([\d.]+)\s+(CardSeen|CardRemoved|CardRelabelled) (\S+) (\S+) #(\d+)", l)
    if m: seen.append([float(m[1]), m[2], m[3], m[4], int(m[5])])
events = [e for e in seen if e[1] == "CardSeen"]
for n, (value, label, zone, rnd, t) in sorted(lay, key=lambda x: x[1][4]):
    hit = next((e for e in events if e[2] == label and t - 0.3 <= e[0] <= t + 4), None)
    if hit: events.remove(hit)
    else: print("not counted:", n, label, zone, "round", rnd, "lay there at", t)
print("events without a card:", events, [e for e in seen if e[1] != "CardSeen"])

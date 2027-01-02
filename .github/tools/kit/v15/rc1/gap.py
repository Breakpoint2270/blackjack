"""Prints the events of a trace around each moment at which known - dealt goes up for good.   gap.py TRACE"""
import re, sys
rows = []
for l in open(sys.argv[1]):
    m = re.search(r"^\s*([\d.]+) (\w+) (\S*) (.*?) sure.*pointer (\S+) near (.*) \| dealt (\d+) known (\d+)", l)
    if m: rows.append((float(m[1]), m[2], m[3], m[4], m[5], m[6], int(m[7]), int(m[8]), l.rstrip()))
# known after the event
for n, r in enumerate(rows):
    after = r[7] + (r[1] == "CardSeen") - (r[1] == "CardRetracted")
    later = [x[7] - x[6] for x in rows[n + 1 : n + 9]]
    if after > r[6] and later and min(later) >= after - r[6] and (n == 0 or rows[n][7] - rows[n][6] < after - r[6]):
        for x in rows[max(0, n - 3) : n + 4]: print(("->" if x is r else "  ") + x[8][:330])
        print()

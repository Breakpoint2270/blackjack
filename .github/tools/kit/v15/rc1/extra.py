"""The moments in a trace at which the app knows more cards than were dealt.   extra.py TRACE"""
import re, sys
last = 0
lines = [l.rstrip() for l in open(sys.argv[1]) if "dealt" in l]
for n, l in enumerate(lines):
    d, k = map(int, re.search(r"dealt (\d+) known (\d+)", l).groups())
    m = re.match(r"\s*([\d.]+) (\w+) (\S*) (\S*) (\S*) sure=([\d.]+)", l)
for n, l in enumerate(lines):
    if "CardSeen" in l or "Retract" in l or "Relabel" in l:
        print(l[:330])

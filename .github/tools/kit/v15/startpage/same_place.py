"""Slow pictures: a card is seen once where it landed, and in the next picture it has been pushed aside and another one lies there."""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
bad = total = 0
for first, second in (("A", "A"), ("6", "3")):
  for third in ("A", "9", "3"):
    for every in (0.1, 0.134, 0.2, 0.25, 0.3, 0.4):
      for flight in (0, 1):
        for stays in (1, 2, 3):
          for pushed in (0, 1):
            table = Table(every=1 / 15)
            table.show(f"{ROUND} {first}o@300,300 {second}o@321,300", pictures=10)
            table.every = every
            if flight: table.show(f"{ROUND} {first}o@300,300 {second}o@321,300 {third}o@406,265")
            table.show(f"{ROUND} {first}o@300,300 {second}o@321,300 {third}o@342,300")
            for n in range(stays):
                table.show(f"{ROUND} {first}o@279,300 {second}o@300,300 {third}o@321,300 5o@343,300")
            if pushed: table.show(f"{ROUND} 5o@327,300 2o@448,240")
            table.show(f"{ROUND} 2o@343,300", pictures=12)
            got = sorted(labels(table.events)); want = sorted([*"10 6 9".split()[:0], first, second, third, "5", "2"])
            base = Table(); base.show(ROUND, pictures=5); want = sorted(want + labels(base.events))
            total += 1
            if got != want:
                bad += 1
                from collections import Counter
                print(first, second, third, "| every", every, "| flight seen", flight, "| lies for", stays, "| seen pushed", pushed, "| missing", dict(Counter(want) - Counter(got)), "too many", dict(Counter(got) - Counter(want)))
print(bad, "of", total)

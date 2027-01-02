"""My card comes to lie where a card of another player lay, which has been taken away.   python stale.py [RULE]"""
import os, sys
sys.path.insert(0, os.environ["TREE"])
import blackjack_coach.vision.tracker as T
from tests.vision.test_tracker import *
from collections import Counter
bad = total = 0; kinds = Counter()
mine, other, dealer = Zone.PLAYER, Zone.OTHER, Zone.DEALER
SEATS = {"small in my box": ("5p@300,400~ 8p@320,400~ Kp@340,400~", (300, 320, 340, 330), 620, 1), "full size beside it": ("5o@900,400 8o@920,400 Ko@940,400", (900, 920, 940, 930), 440, -1)}
for eyes in ("no eyes", "eyes"):
  for seat, (theirs, places, rest_at, _) in SEATS.items():
    for away in (0, 1, 2, 3, 10):
      for goes in ("slides", "jumps"):
        for place in places:
          for third in ("3", "K", "5"):
            table = Table(still_there=lambda c: any(d.label == c.label and d.box == c.box for d in now)) if eyes == "eyes" else Table()
            if eyes == "eyes":
                table.covered = lambda c: False  # what lies there is no larger than a card
            def show(text, pictures=1):
                global now
                now = [card(c) for c in text.split()]
                return table.look(now, pictures)
            others = "2p@200,300~ 4p@220,300~"
            show(f"8p@500,400 8p@520,400 9d@500,100 {theirs} {others}", pictures=15)
            keep = others
            show(f"8p@500,400 8p@520,400 9d@500,100 {keep}", pictures=away)
            zone = "p" if place < 800 else "o"
            if goes == "slides":
                for k in (0.3, 0.6, 0.85):
                    x = round(500 + k * (place - 500)); z = "p" if x < 800 else "o"
                    show(f"8{z}@{x},400 8p@{round(520 + k * (rest_at - 520))},400 9d@500,100 {keep}")
            show(f"8{zone}@{place},400 8p@{rest_at},400 9d@500,100 {keep}", pictures=15)
            show(f"8{zone}@{place},400 8p@{rest_at},400 {third}p@{rest_at + 20},400 9d@500,100 {keep}", pictures=15)
            show(f"8{zone}@{place},400 {third}{zone}@{place + 20},400 8p@{rest_at},400 {third}p@{rest_at + 20},400 9d@500,100 {keep}", pictures=15)
            want = Counter([("8", mine), ("8", mine), (third, mine), (third, mine), ("9", dealer), ("5", other), ("8", other), ("K", other), ("2", other), ("4", other)])
            got = Counter(on_the_table(table.events))
            total += 1; kinds[eyes, seat, away, goes, "all"] += 1
            if got != want:
                bad += 1; kinds[eyes, seat, away, goes, "wrong"] += 1
                if "-v" in sys.argv: print(eyes, seat, "| away for", away, "|", goes, "| to", place, "| third", third, "| missing", {f"{l} {z.value}": n for (l, z), n in (want - got).items()}, "too many", {f"{l} {z.value}": n for (l, z), n in (got - want).items()})
for (e, s, a, g, w), n in sorted(kinds.items()):
    if w == "wrong": print(e, "|", s, "| away", a, "|", g, "|", n, "of", kinds[e, s, a, g, "all"])
print(bad, "wrong of", total)

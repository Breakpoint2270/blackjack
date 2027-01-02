from pathlib import Path
p = Path("/tmp/work/v15/mut/specs/seat3.py"); s = p.read_text()
a = s.index('S = "here'); b = s.index(' "newest not cleared"')
s = s[:a] + '''S = "if _shared(known.box, card.box) >= 0.5 and not has_gone(known, hand)"
G = "return still_there is not None and not still_there(known.latest)"
M = {
 "share 0.9": (S, S.replace("0.5", "0.9")),
 "share 0.1": (S, S.replace("0.5", "0.1")),
 "share of the larger": ("return wide * high / min(a.w * a.h, b.w * b.h)", "return wide * high / max(a.w * a.h, b.w * b.h)"),
 "the first and not the best": ("return max(here, key=lambda known: here[known], default=None)", "return next(iter(here), None)"),
 "without leftovers": ("for hand in (*self._hands, *self._leftovers)\\n            for known in hand.cards", "for hand in self._hands\\n            for known in hand.cards"),
 "taken away, too": (G, "return False"),
 "no eyes, no card": (G, "return still_there is None or not still_there(known.latest)"),
 "asked each time": ("            if known.hidden:\\n                return still_there", "            if True:\\n                return still_there"),
 "hand not asked": ("return bool(beside) and next(left, None) is None", "return False"),
 "alone has gone": ("return bool(beside) and next(left, None) is None", "return next(left, None) is None"),
 "covered ones beside count": ("beside = [c for c in hand.cards if c is not known and not c.hidden]", "beside = [c for c in hand.cards if c is not known]"),
 "any rank beside will do": ("for d in picture if d.label == c.label and _is_still(c.box, d.box))\\n            return bool", "for d in picture if _is_still(c.box, d.box))\\n            return bool"),
''' + s[b:]
p.write_text(s)

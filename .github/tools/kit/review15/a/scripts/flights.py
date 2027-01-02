"""Other ways in which a table may deal its cards: from elsewhere, slower, at a constant speed, making room faster or slower.
Used by fuzz_tracker.py and replay_pixels2.py:

  --shoe X Y     where the cards come from, in shares of the picture (the mock tables always take the upper right corner)
  --slide S      seconds of a flight at normal speed
  --linear       at a constant speed, not "fast at first, then settling"
  --shift S      seconds that a hand takes to make room
  --arrival KIND "slide", "slide and flip", "pop" or "fade"
  --interval S   seconds from one card to the next
  --gap X        how far the cards of a hand lie apart, in card widths (Fan.dx)
"""
from dataclasses import replace


def options(p):
    p.add_argument("--shoe", type=float, nargs=2)
    p.add_argument("--slide", type=float)
    p.add_argument("--linear", action="store_true")
    p.add_argument("--shift", type=float)
    p.add_argument("--arrival")
    p.add_argument("--interval", type=float)


def look_for(o, seed, seats, how):
    motion = {k: getattr(o, k) for k in ("slide", "shift", "arrival", "interval") if getattr(o, k, None) is not None}
    if not motion:
        return how
    from blackjack_coach.vision.mock.looks import random_look
    look = how.get("look") or random_look(seed, seats=seats)
    return {"look": replace(look, motion=replace(look.motion, **motion))}


def change(scene, o):
    line = scene.timeline
    if getattr(o, "shoe", None):
        line._shoe_spot = (line.size[0] * o.shoe[0], line.size[1] * o.shoe[1])
    if getattr(o, "linear", False):
        from blackjack_coach.vision.mock.timeline import Path

        def at(self, t):
            for start, end, x0, y0, x1, y1 in reversed(self._moves):
                if t >= start:
                    if t >= end:
                        return x1, y1
                    u = (t - start) / (end - start)
                    return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
            return self._moves[0][2], self._moves[0][3]
        Path.at = at

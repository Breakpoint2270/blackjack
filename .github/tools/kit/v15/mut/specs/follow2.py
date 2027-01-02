"""The parts of the following rules that no test of the first selection needs: the other tracker tests."""
import runpy
base = runpy.run_path("/tmp/work/v15/mut/specs/follow.py")
T = base["T"]
TESTS = [base["TESTS"][0], "-k", "not (" + base["TESTS"][2] + ")"]
NAMES = ["slid: to the right, too", "slid: off the row", "arriving: flown over for ever", "arriving: from anywhere", "arriving: known ones are no nearer",
         "last one: hidden, too", "last one: of one that lies still", "last one: not the nearest", "last one: has not slid", "followed here: from any card", "followed here: anywhere",
         "another: also one that is seen", "another: also of another rank", "slides: hidden or buried", "slides: another look", "slides: another suit", "slides: one on its way",
         "into the row: any height", "ahead: back, too", "ahead: not straight"]
M = {k: base["M"][k] for k in NAMES}
M["aside: not beside a hand"] = ("""        return self._has_slid(lay, now.box) and any(
            abs(c.box.y - lay.y) <= _room(lay) and 0 < lay.x - c.box.x <= beside
            for c in self._cards(now.zone)
        )
""", """        return self._has_slid(lay, now.box)
""")
M["aside: in another row"] = ("            abs(c.box.y - lay.y) <= _room(lay) and 0 < lay.x - c.box.x <= beside\n", "            0 < lay.x - c.box.x <= beside\n")
M["aside: at once"] = ("            if before is not None and before.pictures > 1 and self._was_pushed_aside(before, card):", "            if before is not None and self._was_pushed_aside(before, card):")
M["best move: another one"] = ("""            return self._is_beyond_its_cover(card, place.box, lie) or self._is_another_one(
                hand, card, place, places
            )
""", """            return self._is_beyond_its_cover(card, place.box, lie)
""")
M["lies still: never"] = ("                if place != card.box and self._lies_still(card, still_there):\n", "                if False:\n")
M["lies still: shifted"] = ("            if not self._lies_still(card, still_there):\n                card.latest = replace(card.latest, box=_moved(card.box, shift))", "            if True:\n                card.latest = replace(card.latest, box=_moved(card.box, shift))")
M["lies still: taken"] = ("        if still_there is None or self._is_taken(card) is not False:\n            return False\n        others", "        if still_there is None:\n            return False\n        others")
M["lies still: others"] = ("        others = [c for c in self._cards() if c is not card and not c.hidden]\n", "        others = []\n")
M["lies still: offset"] = ("                    card.offset = _shift(mate.box, card.box)\n                else:", "                    pass\n                else:")
M["cover: never"] = ("self._is_beyond_its_cover(card, place.box, lie) or ", "")
M["cover: not in lone moves"] = ("                    and not self._is_beyond_its_cover(card, reading.latest.box, lie)\n", "")
M["row: never"] = ("        if there and card not in hand.pair and min(", "        if False and min(")
M["row: a pair, too"] = ("        if there and card not in hand.pair and min(", "        if there and min(")

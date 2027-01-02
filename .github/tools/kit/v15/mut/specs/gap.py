T = "vision/tracker.py"
K = "pushed_together or beside_the_first_even or taken_for_his_neighbours or equal_card_of_the_next_round or off_the_table or until_they_left or could_not_be_read or suits_can_be_seen"
TESTS = ["tests/vision/test_tracker.py", "-k", K]
TESTS2 = ["tests/vision/test_tracker.py", "-n", "2"]
M = {
 "never closes the gap": ("                    if self._has_closed_the_gap(card, reading.latest.box):\n                        moved = True\n", ""),
 "my cards too": ("        if card.zone is not Zone.OTHER:\n            return False\n        there = [", "        there = ["),
 "covered ones are in sight": ("in_sight = [c for c in old if c.seen_at >= new.counted_at]", "in_sight = [c for c in old if not c.hidden]"),
 "hidden ones count": ("if c is not card and not c.hidden and c.counted_at <= card.seen_at", "if c is not card and c.counted_at <= card.seen_at"),
 "later ones count": ("if c is not card and not c.hidden and c.counted_at <= card.seen_at", "if c is not card and not c.hidden"),
 "any row": ("if c.box.x < card.box.x and abs(c.box.y - card.box.y) <= _room(card.box)]", "if c.box.x < card.box.x]"),
 "on both sides": ("if c.box.x < card.box.x and abs(c.box.y - card.box.y) <= _room(card.box)]", "if abs(c.box.y - card.box.y) <= _room(card.box)]"),
 "the farthest one": ("first = max(row, key=lambda c: c.box.x)", "first = min(row, key=lambda c: c.box.x)"),
 "larger hands too": ("        if any(c in there for c in self._hand_of(first).cards if c is not first):\n            return False  # A larger hand lies close together already.\n", ""),
 "any height": ("return level and 0 < place.x - first.box.x", "return 0 < place.x - first.box.x"),
 "to the left too": ("return level and 0 < place.x - first.box.x <=", "return level and place.x - first.box.x <="),
 "any distance": ("return level and 0 < place.x - first.box.x <= _SLIDE * self._width(place)", "return level and 0 < place.x - first.box.x"),
 "a whole card": ("return level and 0 < place.x - first.box.x <= _SLIDE * self._width(place)", "return level and 0 < place.x - first.box.x <= self._width(place)"),
 "not there although not read": ("if card.under or (card.hidden and still_there is not None and still_there(card.latest)):", "if card.under:"),
 "there although found": ("if card.under or (card.hidden and still_there is not None and still_there(card.latest)):", "if card.under or (still_there is not None and still_there(card.latest)):"),
 "never untangled": ("turned_up = [*turned_up, *self._mixed_up_on_their_way(alike)]", "turned_up = list(turned_up)"),
 "stay mixed up": ("        for reading in turned_up:\n            reading.leaving = None\n", ""),
 "missed ones too": ("            if r.leaving is not None\n            and not r.missed\n            and r.leaving.label", "            if r.leaving is not None\n            and r.leaving.label"),
 "other ranks too": ("            and r.leaving.label == r.latest.label\n            and _is_another_suit(r.leaving, r.latest, alike)\n        ]", "            and _is_another_suit(r.leaving, r.latest, alike)\n        ]"),
}

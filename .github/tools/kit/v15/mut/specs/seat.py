T = "vision/tracker.py"
TESTS = ["tests/vision/test_tracker.py", "-k", "joined_with_something or cut_short_at_first or upper_one_of_two or stays_what_it_was or something_covers_a_part or tail_was_covered or step_by_step or beside_a_box_is_counted_once or beside_my_box_is_not_counted_again or come_to_lie_where_another or table_turns_dark"]
M = {
 "not seated as known": ("        if known is not None:\n            return replace(card, zone=known.zone, small=known.latest.small)\n", ""),
 "only in my box": ("        if known is not None:\n            return replace(card, zone=known.zone", "        if known is not None and known.in_my_box:\n            return replace(card, zone=known.zone"),
 "not its size": ("zone=known.zone, small=known.latest.small)", "zone=known.zone)"),
 "never as it was": ("        return known.latest if known.height >= 0.9 * beside.height else card\n", "        return card\n"),
 "always as it was": ("        return known.latest if known.height >= 0.9 * beside.height else card\n", "        return known.latest\n"),
 "no margin": ("card.rank_height <= 1.1 * known.latest.rank_height + 1", "card.rank_height <= known.latest.rank_height"),
 "as it was for any rank": ("            or known.label != card.label\n            or card.rank", "            or card.rank"),
 "not the other way round": ("if not (_contains(card.box, known.box) or _contains(known.box, card.box)):", "if not _contains(card.box, known.box):"),
 "only the other way round": ("if not (_contains(card.box, known.box) or _contains(known.box, card.box)):", "if not _contains(known.box, card.box):"),
 "without leftovers": ("for known in (c for hand in (*self._hands, *self._leftovers) for c in hand.cards):", "for known in (c for hand in self._hands for c in hand.cards):"),
 "taken away, too": ("            if not known.hidden or still_there is None or still_there(known.latest):\n                return known\n", "            return known\n"),
 "no eyes, no card": ("not known.hidden or still_there is None or still_there(known.latest)", "not known.hidden or (still_there is not None and still_there(known.latest))"),
 "asked each time": ("not known.hidden or still_there is None or still_there(known.latest)", "still_there is None or still_there(known.latest)"),
 "exact": ("box.x <= part.x + 2\n        and box.y <= part.y + 2\n        and part.right <= box.right + 2\n        and part.bottom <= box.bottom + 2", "box.x <= part.x\n        and box.y <= part.y\n        and part.right <= box.right\n        and part.bottom <= box.bottom"),
 "farthest card": ("beside = min(others, key=lambda c: _distance(c.box, known.box), default=known)", "beside = max(others, key=lambda c: _distance(c.box, known.box), default=known)"),
}

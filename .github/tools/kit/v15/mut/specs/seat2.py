T = "vision/tracker.py"
TESTS = ["tests/vision/test_tracker.py"]
M = {
 "not seated as known": ("        if known is not None and known.in_my_box:\n            return replace(card, zone=known.zone, small=known.latest.small)\n", ""),
 "also outside my box": ("        if known is not None and known.in_my_box:\n", "        if known is not None:\n"),
 "never as it was": ("        return known.latest if known.height >= 0.9 * beside.height else card\n", "        return card\n"),
 "always as it was": ("        return known.latest if known.height >= 0.9 * beside.height else card\n", "        return known.latest\n"),
 "no margin": ("card.rank_height <= 1.1 * known.latest.rank_height + 1", "card.rank_height <= known.latest.rank_height"),
 "as it was for any rank": ("            or known.label != card.label\n            or card.rank", "            or card.rank"),
 "not the other way round": ("if _contains(card.box, c.box) or _contains(c.box, card.box)]", "if _contains(card.box, c.box)]"),
 "only the other way round": ("if _contains(card.box, c.box) or _contains(c.box, card.box)]", "if _contains(c.box, card.box)]"),
 "buried ones, too": ("for c in hand.cards if not c.buried)\n        there", "for c in hand.cards)\n        there"),
 "without leftovers": ("        cards = (c for hand in (*self._hands, *self._leftovers) for c in hand.cards if not c.buried)", "        cards = (c for hand in self._hands for c in hand.cards if not c.buried)"),
 "any of them": ("return min(there, key=lambda c: (c.label != card.label, c.hidden), default=None)", "return there[-1] if there else None"),
 "exact": ("box.x <= part.x + 2\n        and box.y <= part.y + 2\n        and part.right <= box.right + 2\n        and part.bottom <= box.bottom + 2", "box.x <= part.x\n        and box.y <= part.y\n        and part.right <= box.right\n        and part.bottom <= box.bottom"),
 "farthest card": ("beside = min(others, key=lambda c: _distance(c.box, known.box), default=known)", "beside = max(others, key=lambda c: _distance(c.box, known.box), default=known)"),
}

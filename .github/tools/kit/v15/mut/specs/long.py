T = "vision/tracker.py"
TESTS = ["tests/vision/test_tracker.py", "-k", "my_long_hand or closed_up or close_together or new_deal or long_hand"]
TESTS2 = ["tests/vision/test_tracker.py", "-n", "2"]
M = {
 "nearest of all": ("beside = _nearest(card, [c for c in others if c.hidden <= reading.pictures + 1])", "beside = _nearest(card, others)"),
 "never buried all along": ("        buried = all(c.seen_at <= card.counted_at for c in others)\n", "        buried = False\n"),
 "always buried": ("        buried = all(c.seen_at <= card.counted_at for c in others)\n", "        buried = True\n"),
 "under says nothing": (" and beside.hidden > 0 and not any(c.under for c in others)", " and beside.hidden > 0"),
 "still beside": ("covered = beside in soon and beside.hidden > 0 and", "covered = beside in soon and"),
 "place not taken": ("if under.hidden and (taken or (stale and not lay_left)):", "if under.hidden and stale and not lay_left:"),
 "midst to the very end": ("            lie = [r for r in lie if last is None or r.latest.box.x - last.box.x <= _give(last.box)]\n", ""),
 "last of all": ("return max((c for c in self.cards if not c.buried), key=lambda c: c.box.x, default=None)", "return max(self.cards, key=lambda c: c.box.x, default=None)"),
 "soon needed": ("(soon or buried)):", "soon):"),
}

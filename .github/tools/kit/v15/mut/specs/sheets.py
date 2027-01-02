T = "vision/sheets.py"
R = "vision/recogniser.py"; F = "vision/familiar.py"
TESTS = ["tests/vision/test_sheets.py", "tests/vision/test_mock_trainer.py", "-n", "2", "-k", "not upright_cards_are_never and not split_hands and not every_card"]
M = {
 "margin 1": ("_MARGIN = 4", "_MARGIN = 1"),
 "never compared": ("known if known and np.array_equal(known.look, now.look) else now", "known or now"),
 "never the same": ("known if known and np.array_equal(known.look, now.look) else now", "now"),
 "blocks not compared": [("before = {(sheet.place, sheet.blocks.tobytes()): sheet for sheet in self.all}", "before = {sheet.place: sheet for sheet in self.all}"), ("before.get((now.place, now.blocks.tobytes()))", "before.get(now.place)")],
 "look of the whole rectangle": ("look = cv2.copyTo(part, whole[:high, :wide])", "look = part.copy()"),
 "ends where the piece ends": ("whole - (whole - end) // BLOCK * BLOCK", "end"),
 "holds whole rectangle": ("return 0 <= row < rows and 0 <= column < columns and bool(self.blocks[row, column])", "return 0 <= row < rows and 0 <= column < columns"),
 "only mine are kept": ("for sheet in sheets.all if sheet in self._known", "for sheet in places if sheet in self._known"),
 "box: no margin": ("self._can_be_mine(place, max(high), dark.shape)", "self._can_be_mine(place, 12, dark.shape)", R),
 "face as wide as it seems": ("right = face.x + min(face.w, round(_HIGH[1] * face.h))", "right = face.right", R),
 "both": [("self._can_be_mine(place, max(high), dark.shape)", "self._can_be_mine(place, 12, dark.shape)", R), ("right = face.x + min(face.w, round(_HIGH[1] * face.h))", "right = face.right", R)],
 "dealer's back searched": ("            return False  # such as the back of the dealer's other card", "            pass", R),
 "letters searched": ("_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 0.4, 9", "_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 0.4, 0", R),
 "short ones searched": ("_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 0.4, 9", "_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 0.0, 9", R),
 "only long ones": ("_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 0.4, 9", "_LEAST_LEFT, _LEAST_LONG, _LEAST_BLANK = 3, 1.2, 9", R),
 "corners: no rim": ("rim, end, foot = _JUMP + 1, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", "rim, end, foot = 0, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", F),
 "corners: no end": ("rim, end, foot = _JUMP + 1, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", "rim, end, foot = _JUMP + 1, 0, 0", F),
 "corners: old print": ("if (paper, usual) != (self._paper, size):", "if usual is None:", F),
}

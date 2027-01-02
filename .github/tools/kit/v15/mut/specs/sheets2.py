T = "vision/sheets.py"
R = "vision/recogniser.py"; F = "vision/familiar.py"
TESTS = ["tests/vision/test_sheets.py", "tests/vision/test_mock_trainer.py", "-n", "2", "-k", "not upright_cards_are_never and not split_hands and not every_card"]
LIMITS = "_LEAST_LEFT, _LEAST_BLANK = 3, 9"
M = {
 "box: no margin": ("if blank[n] >= _LEAST_BLANK\n            and self._can_be_mine(place := Rect(*(BLOCK * v for v in box)), high, dark.shape)", "if blank[n] >= _LEAST_BLANK\n            and self._can_be_mine(place := Rect(*(BLOCK * v for v in box)), 12, dark.shape)", R),
 "face as wide as it seems": ("right = face.x + min(face.w, round(_HIGH[1] * face.h))", "right = face.right", R),
 "dealer's back searched": ("            return False  # such as the back of the dealer's other card", "            pass", R),
 "letters searched": (LIMITS, "_LEAST_LEFT, _LEAST_BLANK = 3, 0", R),
 "only if much is blank": (LIMITS, "_LEAST_LEFT, _LEAST_BLANK = 3, 60", R),
 "only if much is left": (LIMITS, "_LEAST_LEFT, _LEAST_BLANK = 12, 9", R),
 "box not asked": ("        left, top, right, bottom = self._calibration.player_zone\n        return (", "        left, top, right, bottom = self._calibration.player_zone\n        return True or (", R),
 "doubtful ones are upright too": ("for find in found if find.chance >= _DOUBTFUL):", "for find in found):", R),
 "lying ones are upright too": ("if face.w < min(FAR, _ON_ITS_SIDE * face.h):  # it is upright", "if True:", R),
 "corners: no rim": ("rim, end, foot = _JUMP + 1, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", "rim, end, foot = 0, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", F),
 "corners: no end": ("rim, end, foot = _JUMP + 1, size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6", "rim, end, foot = _JUMP + 1, 0, 0", F),
 "corners: old print": ("if (paper, usual) != (self._paper, size):", "if usual is None:", F),
}

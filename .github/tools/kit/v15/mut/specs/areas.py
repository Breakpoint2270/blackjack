T = "vision/shuffles.py"
TESTS = ["tests/vision/test_shuffles.py", "-n", "2"]
M = {
 "last rows left out": ("top, bottom = int(rows[0]) // _SQUARE, int(rows[-1]) // _SQUARE + 1", "top, bottom = int(rows[0]) // _SQUARE, max(int(rows[0]) // _SQUARE + 1, int(rows[-1]) // _SQUARE)"),
 "all columns": ("left, right = int(columns[0]) // _SQUARE, int(columns[-1]) // _SQUARE + 1", "left, right = 0, now.shape[1] // _SQUARE"),
 "one channel": ("rows = np.flatnonzero((now != last).any(axis=(1, 2)))", "rows = np.flatnonzero((now[..., 0] != last[..., 0]).any(axis=1))"),
 "nothing is compared with the first": ("        self._last = self._last.copy()\n        self._last[pixels] = now", "        pass"),
 "last is changed in place": ("        self._last = self._last.copy()\n        self._last[pixels] = now", "        self._last[pixels] = now"),
 "inside: all of the part": ("inside = np.kron(there, np.ones((_SQUARE, _SQUARE), bool))", "inside = np.ones(self._last[part].shape[:2], bool)"),
}

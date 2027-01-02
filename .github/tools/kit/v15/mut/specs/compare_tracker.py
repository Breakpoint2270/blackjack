T = "vision/tracker.py"
TESTS = ["tests/vision/test_tracker.py", "-k", "total or settled or nobody_knows or printed or made"]
M = {
 "only the user's are known": ("known = {n: c.truth for n, c in enumerate(cards) if c.truth is not None}", "known = {n: c.truth for n, c in enumerate(cards) if c.truth is not None and c.by_user}"),
 "never a second try": ("if not verdict.fits and verdict.best is None:  # then an earlier", "if False:  # then an earlier"),
 "unexplained ignored": ("if hand.unexplained and not verdict.fits:", "if False:"),
 "unexplained for good": ("if hand.unexplained and not verdict.fits:", "if hand.unexplained:"),
 "unexplained never noted": ("hand.unexplained = not fits(numbers, [LABEL_TO_VALUE[c.truth or c.label] for c in cards])", "pass"),
 "unexplained after an answer": ("            self._hand_of(card).unexplained = False\n", ""),
}

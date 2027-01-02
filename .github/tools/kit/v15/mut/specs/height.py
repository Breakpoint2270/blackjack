T = "vision/tracker.py"
TESTS = ["tests/vision/test_tracker.py", "-n", "2"]
M = {
 "height: never again": ("if self._height[0] is not now or self._height[1] is not last:", "if self._height[0] is None:"),
 "height: last not compared": ("if self._height[0] is not now or self._height[1] is not last:", "if self._height[0] is not now:"),
 "height: now not compared": ("if self._height[0] is not now or self._height[1] is not last:", "if self._height[0] is None or self._height[1] is not last:"),
}

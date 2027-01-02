"""Take parts of the new rules away and see whether a test notices."""
import subprocess, sys, os
T = os.environ["TREE"]
CASES = [
 ("src/blackjack_coach/app/eyes.py", "        _paint_over(picture, table.covered_parts(self._watch.covered))\n", "", "tests/app/test_eyes.py -k own_windows"),
 ("src/blackjack_coach/vision/memory.py", "if share < _DOUBTFUL and not self._is_little and not may_be_it():", "if share < _DOUBTFUL and not may_be_it():", "tests/vision/test_memory.py -k asked_once"),
 ("src/blackjack_coach/vision/memory.py", "                self._is_little = share < _DOUBTFUL\n", "                self._is_little |= share < _DOUBTFUL\n", "tests/vision/test_memory.py -k asked_once"),
 ("src/blackjack_coach/app/eyes.py", "                    if _is_near(there, here) and self._is_another_game(taken, here):\n                        continue\n", "", "tests/app/test_eyes.py -k same_felt"),
 ("src/blackjack_coach/vision/memory.py", "and not ((faint or still_there) and may_be_it())", "and not (faint or still_there)", "tests/app/test_eyes.py -k same_felt"),
 ("src/blackjack_coach/vision/memory.py", "            self._least, self._is_little = _STILL_THERE, True\n", "            self._least = _STILL_THERE\n", "tests/app/test_eyes.py tests/vision/test_memory.py"),
]
for path, old, new, tests in CASES:
    p = os.path.join(T, path); s = open(p).read(); assert s.count(old) == 1, (s.count(old), old)
    open(p, "w").write(s.replace(old, new))
    try:
        r = subprocess.run(f"cd {T} && . /tmp/work/recount/env.sh && timeout 250 $PY -m pytest -q -p no:cacheprovider -n 3 {tests} 2>&1 | grep 'passed\\|failed' | tail -1", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout.strip()
    finally: open(p, "w").write(s)
    print(("NOTICED " if "failed" in r else "NOT noticed ") + old.strip()[:80], "|", r, flush=True)

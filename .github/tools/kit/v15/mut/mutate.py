"""Is every part of a rule held by a test? Works on copies of the tree.   mutate.py SPEC [PART OF NAME ...]

A spec is a python file with T (the file to change, below src/blackjack_coach), TESTS (arguments for pytest) and
M = {name: (old, new)}.  (old, new) may be a list of such pairs.
"""
import hashlib, os, runpy, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SRC = os.environ.get("TREE", "/home/user/blackjack-15")
PY = "/home/user/blackjack-coach/.venv/bin/python"
spec = runpy.run_path(f"/tmp/work/v15/mut/specs/{sys.argv[1]}.py"); only = sys.argv[2:]
def one(item):
    name, pairs = item
    pairs = [pairs] if isinstance(pairs, tuple) else pairs
    d = "/tmp/work/v15/mut/run/" + hashlib.md5((sys.argv[1] + name).encode()).hexdigest()[:12]
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for x in ("src", "tests"): shutil.copytree(f"{SRC}/{x}", f"{d}/{x}", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(f"{SRC}/pyproject.toml", d)
    for n, pair in enumerate(pairs):
        old, new, *where = pair
        f = f"{d}/src/blackjack_coach/{where[0] if where else spec['T']}"
        s = open(f).read()
        if s.count(old) != 1: shutil.rmtree(d, ignore_errors=True); return name, f"!! found {s.count(old)} times"
        open(f, "w").write(s.replace(old, new))
    env = dict(os.environ, PYTHONPATH=f"{d}/src:{d}", QT_QPA_PLATFORM="offscreen", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for tests in (spec["TESTS"], spec.get("TESTS2")):
        if tests is None: break
        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests], cwd=d, env=env, capture_output=True, text=True)
        last = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
        if last: break
    shutil.rmtree(d, ignore_errors=True)
    return name, "held: " + last[0].split("::")[-1][:110] if last else "NOT HELD " + (r.stdout.splitlines() or [r.stderr[-200:]])[-1]
part, parts = map(int, os.environ.get("SHARE", "0/1").split("/"))  # SHARE=2/5: every fifth one, from the third on
mutants = [(k, v) for k, v in spec["M"].items() if not only or any(o in k for o in only)][part::parts]
with ThreadPoolExecutor(4) as pool:
    for name, out in pool.map(one, mutants): print(f"{name:46s} {out}", flush=True)

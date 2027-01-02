"""Pictures of foreign tables and what is known of mine, kept for measuring. python cache.py a|b NUMBER ..."""
import sys, pickle, os
what, numbers = sys.argv[1], [int(n) for n in sys.argv[2:]]
sys.argv = ["x", "0", "0", "0", "/dev/null"]
sys.path.insert(0, "/tmp/work/v15/foreign")
from measure import *
for n in numbers:
    path = f"/tmp/work/v15/foreign/cache/{what}{n}.pkl"
    if os.path.exists(path): continue
    if what == "a":
        m, f = known(n, "trainer" if n == 5 else "random"); thing = (m, f)
    else:
        s = scene(n); thing = s.frame(moment(s, 5)).copy()
    pickle.dump(thing, open(path + ".tmp", "wb")); os.rename(path + ".tmp", path)

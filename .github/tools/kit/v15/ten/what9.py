import sys; sys.path.insert(0, "/tmp/work/v15/ten")
from collections import Counter
import base
found = base.run("trainer", 1, 6, [0.75, 0.8, 0.85])
print(Counter((x[0], x[1], x[2], round(x[3], 1)) for x in found if x[1] in "9" and x[2] != x[1]))

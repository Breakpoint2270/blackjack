"""Parts of the following rules without which games went better."""
import runpy
B = runpy.run_path("/tmp/work/v15/mut/specs/follow2.py")["M"]
once, hand, nearer = B["aside: at once"], B["aside: not beside a hand"], B["arriving: known ones are no nearer"]
M = {"at once": once, "no hand": hand, "no nearer": nearer, "at once, no hand": [once, hand], "at once, no nearer": [once, nearer],
     "all three": [once, hand, nearer]}

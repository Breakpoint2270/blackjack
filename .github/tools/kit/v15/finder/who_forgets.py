import runpy, sys, traceback
from blackjack_coach.vision import memory as mem
forget, find = mem.TableMemory.forget, mem.TableMemory.find
def telling(self):
    print("    forget:", " < ".join(f"{f.name}:{f.lineno}" for f in reversed(traceback.extract_stack()[-6:-1])), flush=True)
    forget(self)
def finding(self, *a, **k):
    place = find(self, *a, **k)
    print("    find ->", place, [getattr(x, "shape", x) for x in a], flush=True)
    return place
mem.TableMemory.forget, mem.TableMemory.find = telling, finding
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")

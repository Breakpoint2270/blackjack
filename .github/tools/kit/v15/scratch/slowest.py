"""The slow pictures one by one with the time of each stage: slowest.py SEED SEATS WxH ROUNDS ABOVE_MS FACTOR"""
import sys, re
src = open("/tmp/work/v15/scratch/stages2.py").read()
a = src.index("process = asliv.mc.TableWatcher.process")
exec(src[:a])
process = asliv.mc.TableWatcher.process
names = ["READER", "  find_corners", " overlooked", "   read(net)", " turned", "tracker", "  tr.piece_of", "  tr.still_there", "shuffles.ShuffleSpotter", "  sh.read words", "printed.Totals", "mem.remember", "mem.laid_over"]
print("    t    ms  since " + " ".join(f"{n.strip()[-9:]:>9}" for n in names))
last = [0.0]
def counted(self, frame, t, *a):
    now.clear(); s = time.thread_time(); out = process(self, frame, t, *a); d = (time.thread_time() - s) * 1000
    if d > above: print(f"{t:6.2f} {d:4.0f} {t - last[0]:5.2f}  " + " ".join(f"{1000 * now[n]:9.0f}" for n in names))
    last[0] = t
    return out
asliv.mc.TableWatcher.process = counted
asliv.play(seed, seats, size, rounds, float(sys.argv[6]))

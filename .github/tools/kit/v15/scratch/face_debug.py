import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import blackjack_coach.vision.tracker as tr
old = tr.Tracker.update
def spy(self, observation, *a, **k):
    if 26.8 <= observation.t <= 27.4:
        for c in observation.cards:
            print(f"   {observation.t:.2f} {c.label} {c.confidence:.2f} {c.zone} rank {c.box} face {getattr(c, 'face', None)}")
    return old(self, observation, *a, **k)
tr.Tracker.update = spy
sys.argv = ["zone_debug.py"] + sys.argv[1:]
exec(open("/tmp/work/v15/scratch/zone_debug.py").read())

import sys, cProfile, pstats
sys.path.insert(0, ".")
from tests.vision.test_watcher import Show, first_deal
show = Show()
pictures = [first_deal().picture(), first_deal().card("5c", 368, 380).picture()]
for n in range(12): show.show(pictures[n % 2], 1 / 15)
for n in range(40): show.show(pictures[1], 1 / 15)
p = cProfile.Profile(); p.enable()
for n in range(200): show.show(pictures[1], 1 / 15)
p.disable(); print(pictures[1].shape)
pstats.Stats(p).sort_stats("tottime").print_stats(22)

"""Is it the same game, card for card and second for second, when the table is drawn in another size?"""
import sys
from blackjack_coach.vision.mock.play import mock_scene

def story(seed, times, animated):
    scene = mock_scene(seed, seats=seed % 3, size=(1000, 640), rounds=3, animated=animated, decision_delay=2.5, times=times)
    line, t, told = scene.timeline, 0.0, []
    while line.finished_at is None or t <= line.finished_at:
        t += 1 / 15
        line.advance(t)
        told += [(round(t, 3), x.data.get("type"), x.data.get("label")) for x in line.truth(t)]
    return told

bad = 0
for seed in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
    for animated in (True, False):
        usual = story(seed, 1.0, animated)
        for times in (0.8, 1.25, 1.5):
            other = story(seed, times, animated)
            if other != usual:
                bad += 1
                first = next((i for i, (a, b) in enumerate(zip(usual, other)) if a != b), min(len(usual), len(other)))
                print(seed, animated, times, len(usual), len(other), usual[first:first + 2], other[first:first + 2])
print("different:", bad)

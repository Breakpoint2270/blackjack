import numpy as np, cv2
from dataclasses import replace
from tests.vision.test_memory import *
from blackjack_coach.vision import memory as M
def say(name, m, table):
    k = m._print; grey, hid = M._grey(table), np.zeros(table.shape[:2], bool)
    rest = k.details.outside(M._gone(k, table, ~hid))
    print(name, "plain", round(k.details.compare(grey, hid).share, 4), "there", round(k.there(table, grey, hid), 4), "| faint", round(k.details.compare(grey, hid, faint=True).share, 4), "there", round(k.there(table, grey, hid, faint=True), 2), "| either", round(k.details.compare(grey, hid, faint=True, either_way=True).share, 2), "| brighter", round(k.details.brighter(grey), 2), "| rest", len(rest.y), "of", len(k.details.y), round(rest.compare(grey, hid).share, 2), "| cards", [round(c.compare(grey, hid).share, 2) for c in m._cards], "| coloured", round(k.coloured(table, hid), 2))
game = round_of(2_900_602); m = memory_of(*game[: len(game) // 2 + 1])
s, t = mock_scene(2_900_701, rounds=1, size=(WIDTH, HEIGHT)), 0.0
while sum(c.resting for c in s.cards_at(t)) < 4: t += .2; s.timeline.advance(t)
other = s.frame(t); say("602-701", m, other); cv2.imwrite("/tmp/work/v15/foreign/602_701.png", np.hstack([game[len(game)//2].picture, other]))
game = round_of(2_900_601); m = memory_of(*game[:3])
some = [x for x in game[3:] if len(x.cards) >= 3]
now = in_another_colour(some[0], 1.6); say("601 x1.6", m, now.picture); cv2.imwrite("/tmp/work/v15/foreign/601_16.png", np.hstack([some[0].picture, now.picture]))

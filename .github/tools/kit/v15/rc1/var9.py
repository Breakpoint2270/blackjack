import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
from dataclasses import replace
from tests.vision.test_mock_trainer import *
rules = replace(RULES, hit_soft_17=True, surrender=SurrenderRule.LATE, penetration=0.75)
for kw in ({}, {"rounds": 2}):
    for step in (None, 0.5, 0.1):
        scene = scene_of(71000, g.basic_strategy, seats=3, rules=rules, decision_delay=1.0, **kw)
        t = 0.0
        while step and t < 27.8 - 1e-9:
            t += step; scene.timeline.advance(t)
        scene.timeline.advance(27.8)
        print(kw, step, [(c.label, round(c.rank[0])) for c in scene.cards_at(27.8) if c.zone is Zone.PLAYER])
from blackjack_coach.verify import moving_cards as mc
print(rules); print(mc.Table(71000, mc.Kind("x"), 2, True).rules); print(mc.TRAINERS_TABLE, SIZE)
for r in (rules, mc.Table(71000, mc.Kind("x"), 2, True).rules):
    for rounds in (0, 2):
        scene = mock_scene(71000, look=themed_look("trainer", seed=71000, seats=3), seats=3, rules=r, size=(1512, 806), rounds=rounds, decision_delay=1.0)
        t = 0.0
        while t < 27.8 - 1e-9:
            t += 0.1; scene.timeline.advance(t)
        print(rounds, [(c.label, round(c.rank[0])) for c in scene.cards_at(27.8) if c.zone is Zone.PLAYER])

"""I split all pairs at the trainer's table with other players beside me. Are all cards that lie there read rightly?
splits.py NAME FIRST COUNT PROCESSES SEATS ROUNDS      (TREE says which code)"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
from collections import Counter
from multiprocessing import get_context
def one(job):
    seed, seats, rounds = job
    import cv2; cv2.setNumThreads(1)
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.mock.looks import themed_look
    from blackjack_coach.vision.mock import game as g
    from blackjack_coach.verify import moving_cards as mc
    from blackjack_coach.vision.ranks import built_in
    from blackjack_coach.vision.recogniser import Recogniser
    from blackjack_coach.interfaces import Action, Calibration, Rect
    def splitting(asked):
        return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)
    scene = mock_scene(seed, seats=seats, size=mc.TRAINERS_TABLE, rules=mc.Table(seed, mc.Kind("x"), rounds, True).rules, look=themed_look("trainer", seed=seed, seats=seats), rounds=rounds, policy=splitting)
    wide, high = scene.pixels
    line = scene.timeline
    reader = Recogniser(Calibration(Rect(0, 0, wide, high), line.dealer_zone, line.player_zone), built_in())
    got, wrong, t, hands = Counter(), {}, 0.0, 0
    while line.finished_at is None or t < line.finished_at + 0.5:
        line.advance(t)
        cards = [c for c in scene.cards_at(t) if c.label and c.resting and c.flat]
        mine = [c for c in cards if c.zone.value == "player"]
        hands = max(hands, len({c.hand for c in mine}))
        if len({c.hand for c in mine}) >= 3:
            seen = reader.observe(scene.frame(t), t).cards
            for c in mine:
                if c.clear < 0.85: continue
                x, y, w, h = c.rank
                near = [s for s in seen if abs(s.box.center[0] - x - w / 2) < 0.45 * h and abs(s.box.center[1] - y - h / 2) < 0.45 * h]
                kind = "right" if [s.label for s in near] == [c.label] else "nothing" if not near else "wrong"
                got[kind] += 1
                if kind != "right": wrong.setdefault((c.number, c.label, kind), (round(t, 1), round(x), round(y), round(c.clear, 2), [(s.label, round(s.confidence, 2)) for s in near]))
            t += 0.5
        else:
            if int(t * 2) % 4 == 0: reader.observe(scene.frame(t), t)
            t += 0.5
    return seed, hands, got, wrong
if __name__ == "__main__":
    name, first, count, procs, seats, rounds = sys.argv[1], *map(int, sys.argv[2:7])
    total = Counter()
    with get_context("spawn").Pool(procs) as pool:
        for seed, hands, got, wrong in pool.imap_unordered(one, [(first + k, seats, rounds) for k in range(count)]):
            total += got; total["games"] += 1; total[f"{hands} hands"] += 1
            if wrong: print(name, seed, hands, "hands", dict(got), list(wrong.items())[:5], flush=True)
    print(name, seats, "seats", dict(sorted(total.items())), flush=True)

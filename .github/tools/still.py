"""Rounds with a missed card at tables without any animation.   still.py SEATS TRAINERS(1/0) FIRST COUNT PROCESSES [FPS [ANIMATED]]"""
import os, sys, random
sys.path.insert(0, os.environ["TREE"] + "/src")
from collections import Counter
from multiprocessing import get_context
def one(job):
    seed, seats, trainers, fps, animated = job
    import cv2; cv2.setNumThreads(1)
    from blackjack_coach.verify import moving_cards as mc
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.mock.looks import themed_look
    table = mc.Table(seed, mc.Kind("still", taken=fps), 4, trainers)
    scene = mock_scene(seed, seats=seats, size=mc.TRAINERS_TABLE if trainers else mc.TABLE, rules=table.rules, look=themed_look("trainer", seed=seed, seats=seats) if trainers else None, rounds=4, animated=animated, decision_delay=1.0)
    line = scene.timeline
    cal = mc.Calibration(mc.Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone)
    watcher = mc.TableWatcher(cal, mc.VisionConfig(fps=fps)); session = mc.GameSession(table.rules, manual=False)
    dealt, zone_of, t, last = {}, {}, 0.0, None; rounds = {}; frame_last = None
    lay = {}  # all that lay there face up, even if another card covered most of it at once
    while line.finished_at is None or t < line.finished_at + 2.0:
        line.advance(t)
        frame = scene.frame(t)
        for card in scene.cards_at(t):
            if card.flat and card.resting and card.label: lay[card.number] = mc.LABEL_TO_VALUE[card.label]
            if card.flat and card.resting and card.clear >= 0.85: dealt[card.number] = (mc.LABEL_TO_VALUE[card.label], card.round); zone_of[card.number] = card.zone
        for event in watcher.process(frame, t): session.handle(event)
        now = max((r for _, r in dealt.values()), default=None)
        if now != last and last is not None:
            pass
        last = now
        want = Counter(v for v, _ in dealt.values()); got = mc._counted(session, table.rules)
        rounds[now] = ((want - got).total(), (got - Counter(lay.values())).total(), len(dealt))
        t += 1 / fps
    got = mc._counted(session, table.rules); every = Counter(lay.values())
    return seed, rounds, len(dealt), (len(lay), (every - got).total(), (got - every).total())
if __name__ == "__main__":
    seats, trainers, first, count, procs = (int(v) for v in sys.argv[1:6]); fps = float(sys.argv[6]) if len(sys.argv) > 6 else 15.0; animated = len(sys.argv) > 7 and sys.argv[7] == "1"
    bad = n = cards = missed = twice = 0; lay = [0, 0, 0]
    with get_context("spawn").Pool(procs) as pool:
        for seed, rounds, dealt, zones in pool.imap_unordered(one, [(first + k, seats, bool(trainers), fps, animated) for k in range(count)]):
            before = (0, 0)
            for r in sorted(k for k in rounds if k is not None):
                m, d, _ = rounds[r]; n += 1; bad += m > before[0]; before = (m, d)
            cards += dealt; missed += before[0]; twice += before[1]; lay = [a + b for a, b in zip(lay, zones)]
            if any(before): print('  wrong', seed, rounds, flush=True)
    print(f"seats {seats} {'trainer' if trainers else 'random'} {fps} pictures/s animated {animated}: {n} rounds, {bad} with a missed card; {cards} cards, {missed} missed, {twice} counted twice; of all {lay[0]} cards that lay there {lay[1]} missed, {lay[2]} too many", flush=True)

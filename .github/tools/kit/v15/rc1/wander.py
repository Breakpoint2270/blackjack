"""The mouse pointer wanders over the cards while the game goes on. Are all cards counted once, and whose are they?
wander.py TREES_NAME FIRST COUNT PROCESSES SEATS trainer|random ROUNDS      (TREE says which code)"""
import os, sys, random
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
from collections import Counter
from multiprocessing import get_context
import numpy as np
POINTER = np.array(((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6)))
def one(job):
    seed, seats, trainers, rounds = job
    import cv2; cv2.setNumThreads(1)
    from blackjack_coach.verify import moving_cards as mc
    from blackjack_coach.interfaces import CardSeen, CardRetracted, CardRelabelled, NewRound, Zone, LABEL_TO_VALUE
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.mock.looks import themed_look
    from blackjack_coach.vision.mock.game import basic_strategy
    from blackjack_coach.interfaces import Action
    def splitting(asked):
        return Action.SPLIT if Action.SPLIT in asked.options else basic_strategy(asked)
    def draw(img, x, y, size, black):
        if os.environ.get("NOPOINTER"): return
        pts = np.round((POINTER * size + (x, y)) * 16).astype(np.int32)
        fill, rim = ((0, 0, 0), (255, 255, 255)) if black else ((255, 255, 255), (0, 0, 0))
        cv2.fillPoly(img, [pts], fill, cv2.LINE_AA, 4); cv2.polylines(img, [pts], True, rim, 1, cv2.LINE_AA, 4)
    rng = random.Random(seed * 7 + 1); black = rng.random() < 0.3; size = rng.choice((1.0, 1.0, 1.25, 1.5))
    table = mc.Table(seed, mc.Kind("as at the practice table"), rounds, trainers)
    scene = mock_scene(seed, seats=seats, size=mc.TRAINERS_TABLE if trainers else mc.TABLE, rules=table.rules, look=themed_look("trainer", seed=seed, seats=seats) if trainers else None, rounds=rounds, decision_delay=1.0, policy=splitting if os.environ.get('SPLIT') else basic_strategy)
    line = scene.timeline
    wide, high = scene.pixels
    watcher = mc.TableWatcher(mc.Calibration(mc.Rect(0, 0, wide, high), line.dealer_zone, line.player_zone), mc.VisionConfig())
    dealt, known = {}, {}
    t, at, goal, leave = 0.0, (wide * 0.5, high * 0.9), None, 0.0
    most = 0; since_extra = {}; told = set(); faults = []; lately = []
    while line.finished_at is None or t < line.finished_at + 2.0:
        line.advance(t)
        cards = [c for c in scene.cards_at(t) if c.label]
        most = max(most, len({c.hand for c in cards if c.zone is Zone.PLAYER}))
        if t >= leave:  # a new place: mostly around a rank
            start, since = at, t
            resting = [c for c in cards if c.resting]
            if resting and rng.random() < 0.8:
                c = rng.choice(resting); x, y, w, h = c.rank
                goal = (x + rng.uniform(-14, w + 6), y + rng.uniform(-16, h + 10))
            else:
                goal = (rng.uniform(0, wide), rng.uniform(0, high))
            takes = rng.uniform(0.1, 0.4); leave = t + takes + rng.choice((0.1, 0.3, 0.6, 1.0, 2.0))
        k = min(1.0, (t - since) / takes); at = (start[0] + k * (goal[0] - start[0]), start[1] + k * (goal[1] - start[1]))
        frame = scene.frame(t).copy(); draw(frame, *at, size, black)
        for card in cards:
            if card.flat and card.resting and card.clear >= 0.85: dealt[card.number] = (LABEL_TO_VALUE[card.label], card.zone)
        for e in watcher.process(frame, t):
            if os.environ.get("TRACE"):
                near = [(c.label, c.zone.value, tuple(round(v) for v in c.rank), round(c.clear, 2)) for c in cards if abs(c.rank[0] - at[0]) < 60 and abs(c.rank[1] - at[1]) < 60]
                print(f"   {t:6.2f} {type(e).__name__} {getattr(e, 'card_id', '')} {getattr(e, 'label', '')} {getattr(getattr(e, 'zone', ''), 'value', '')} sure={getattr(e, 'confidence', 0):.2f} ask={getattr(e, 'needs_confirmation', '')} | pointer {at[0]:.0f},{at[1]:.0f} near {near} | dealt {len(dealt)} known {len(known)}", flush=True)
            if isinstance(e, CardSeen): lately.append((round(t, 2), 'seen', e.label, e.zone.value, round(e.confidence, 2), e.needs_confirmation))
            if isinstance(e, CardRelabelled): lately.append((round(t, 2), 'now', e.label))
            if isinstance(e, CardSeen): known[e.card_id] = (LABEL_TO_VALUE[e.label], e.zone)
            elif isinstance(e, CardRetracted): known.pop(e.card_id, None)
            elif isinstance(e, CardRelabelled) and e.card_id in known: known[e.card_id] = (LABEL_TO_VALUE[e.label], known[e.card_id][1])
        extra = Counter(v for v, _ in known.values()) - Counter(v for v, _ in dealt.values())
        for v in list(since_extra):
            if extra[v] < since_extra[v][1]: del since_extra[v]
        for v, n in extra.items():
            if v not in since_extra or since_extra[v][1] < n: since_extra[v] = (t, n, at, [(c.label, c.zone.value, tuple(round(k) for k in c.rank), round(c.clear, 2)) for c in cards if abs(c.rank[0] - at[0]) < 60 and abs(c.rank[1] - at[1]) < 60], [e for e in lately if t - e[0] < 0.2])
            elif t - since_extra[v][0] > 1.5 and (v, since_extra[v][0]) not in told:
                told.add((v, since_extra[v][0])); faults.append((v, round(since_extra[v][0], 2), tuple(round(k) for k in since_extra[v][2]), since_extra[v][3], since_extra[v][4]))
        if os.environ.get("READS"):
            lo, hi, x0, x1, y0, y1 = (float(v) for v in os.environ["READS"].split())
            if lo <= t <= hi:
                o = watcher._observation
                print(f"   {t:6.2f} pointer {at[0]:.0f},{at[1]:.0f} reads", [(c.label, c.box.x, c.box.y, c.box.w, c.box.h, round(c.confidence, 2)) for c in o.cards if x0 <= c.box.x <= x1 and y0 <= c.box.y <= y1], "| there", [(c.label, round(c.rank[0]), round(c.rank[1]), c.resting, round(c.clear, 2)) for c in cards if x0 <= c.rank[0] <= x1 and y0 <= c.rank[1] <= y1], flush=True)
        if os.environ.get("SAVE"):
            lo, hi, folder = os.environ["SAVE"].split()
            if float(lo) <= t <= float(hi):
                cv2.imwrite(f"{folder}/{seed}_{t:07.3f}.png", frame)
        t += 1 / 15
    want, got = Counter(v for v, _ in dealt.values()), Counter(v for v, _ in known.values())
    whose = Counter(dealt.values()) - Counter(known.values())
    return seed, len(dealt), dict(want - got), dict(got - want), {f"{v} {z.value}": n for (v, z), n in whose.items()}, most, faults
if __name__ == "__main__":
    name, first, count, procs, seats, kind, rounds = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6], int(sys.argv[7])
    total = Counter()
    with get_context("spawn").Pool(procs) as pool:
        for seed, n, missed, twice, whose, most, faults in pool.imap_unordered(one, [(first + k, seats, kind == "trainer", rounds) for k in range(count)]):
            total["cards"] += n; total["missed"] += sum(missed.values()); total["too many"] += sum(twice.values()); total["games"] += 1; total[f"up to {most} hands"] += 1
            bad = bool(missed or twice); total["games with a wrong count"] += bad; total["games with a wrong seat"] += bool(whose) and not bad
            if bad or whose: print(name, seed, n, "cards | missing", missed, "| too many", twice, "| wrong seat", whose, flush=True)
            for fault in faults: print('      ', seed, 'one', fault[0], 'too many since', fault[1], 'pointer', fault[2], 'near', fault[3], '| events', fault[4], flush=True)
    print(name, kind, seats, "seats", dict(total), flush=True)

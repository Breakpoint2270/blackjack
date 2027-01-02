"""Whole games drawn picture by picture and read by the app's own watcher, in more ways than in the app's own checks: the
trainer's look at its real size, splits at every chance, a simulator that stops or draws seldom. The referee of the
mock table compares every card: how often, whose, which hand, which round. Also lists readings that never settle.

python replay_pixels.py FIRST NUMBER [--look trainer|random] [--split] [--seats N] [--stop S] [--drawn D] [--fps F] [--times X]
                        [--still] [--rounds R] [--speed V] [--delay D] [--seconds LIMIT] [--processes P] [--size W H]
                        [--since ROUND] [--until ROUND]   watch only these rounds
                        [--reads FROM TO]          prints what is read in each picture of these seconds
                        [--dealer-box LEFT RIGHT]  another box for the dealer's cards, in shares of the width
                        [--boxes offered]          the boxes that the app offers by itself
"""
import argparse, math, multiprocessing, random, sys, time
from collections import Counter

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import flights

KINDS = ("missed", "doubled", "phantoms", "misread", "wrong_zone", "wrong_hand", "rounds_joined", "rounds_torn", "false_shuffles", "needless_questions")


def splitting(asked):
    from blackjack_coach.interfaces import Action
    from blackjack_coach.vision.mock import game as g
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)


def play(job):
    seed, o = job
    import cv2
    from blackjack_coach.config import VisionConfig
    from blackjack_coach.interfaces import LABEL_TO_VALUE, Calibration, Rect, Rules, full_shoe
    from blackjack_coach.app.session import GameSession
    from blackjack_coach.vision import TableWatcher
    from blackjack_coach.vision.mock import game as g
    from blackjack_coach.vision.mock.looks import themed_look
    from blackjack_coach.vision.mock.play import mock_scene
    from blackjack_coach.vision.mock.referee import Referee
    cv2.setNumThreads(1)
    begin = time.time()
    rng = random.Random(f"pixels {seed}")
    rules = Rules(decks=6, double_after_split=True, max_split_hands=4)
    seats = seed % 4 if o.seats is None else o.seats
    size = tuple(o.size) if o.size else ((1512, 806) if o.look == "trainer" else (1100, 720))
    how = flights.look_for(o, seed, seats, {} if o.look == "random" else {"look": themed_look(o.look, seed=seed, seats=seats)})
    scene = mock_scene(seed, seats=seats, size=size, rules=rules, rounds=o.rounds, animated=not o.still, times=o.times,
                       policy=splitting if o.split else g.basic_strategy, decision_delay=o.delay, speed=o.speed, **how)
    line = scene.timeline
    flights.change(scene, o)
    dealer_zone, player_zone = line.dealer_zone, line.player_zone
    if o.boxes == "offered":  # the boxes that the app itself offers at step 2 and 3, when two cards of each lie there
        dealer_zone, player_zone = (0.15, 0.0, 0.85, 0.51), (0.25, 0.51, 0.75, 1.0)
    if o.dealer_box:
        dealer_zone = (o.dealer_box[0], dealer_zone[1], o.dealer_box[1], dealer_zone[3])
    watcher = TableWatcher(Calibration(Rect(0, 0, *scene.pixels), dealer_zone, player_zone), VisionConfig(fps=o.fps))
    if o.yesterday:  # what the app knows of the table (table.png) is from a day when it had other colours
        sys.argv = [sys.argv[0]]
        import theme
        from blackjack_coach.vision.memory import TableLook, TableMemory
        change, today = theme.KINDS[o.yesterday], dict(seats=seats, size=size, rules=rules, rounds=o.rounds, times=o.times)
        if getattr(change, "of_the_picture", False):
            before = change(mock_scene(seed, **today, **how).frame(0.0).copy())
        else:
            before = mock_scene(seed, **today, look=change(how.get("look") or line.look)).frame(0.0).copy()
        learned = TableMemory()
        for n in range(45):
            learned.in_place(before); learned.remember(before, n / 15)
        watcher.table = TableMemory(learned.look)
        print("yesterday's picture of the table, is the table of today in place?", watcher.table.in_place(scene.frame(0.0).copy()), flush=True)
    session, referee = GameSession(rules, manual=False), Referee()
    t = shown = stands = 0.0
    told, lay, still, looked, views, different = {}, (), 0, 0, Counter(), []
    drawn_at, frame, stopped, dealt, stuck, busy = None, None, set(), {}, Counter(), []
    while line.finished_at is None or shown < line.finished_at + 1.5:
        t += 1 / o.fps
        if o.until and line.round > o.until:
            break
        if line.round < o.since:  # not watched yet
            shown = t
            line.advance(shown)
            line.truth(shown)
            continue
        if t >= stands:
            shown += 1 / o.fps
            line.advance(shown)
            if o.stop:
                for c in scene.cards_at(shown):
                    if not c.resting and c.number not in stopped and rng.random() < 0.45:
                        stopped.add(c.number)
                        stands = t + o.stop
                        break
        if o.skip and random.Random(f"skip {seed} {round(t * o.fps)}").random() < o.skip:
            continue  # the app was still busy with the last picture
        moment = math.floor(shown * o.drawn) / o.drawn if o.drawn else shown
        if frame is None or line.moved(drawn_at, moment):
            frame = scene.frame(moment)
        drawn_at = moment
        cards = scene.cards_at(moment)
        for c in cards:
            if c.flat and c.resting and c.clear >= 0.85:
                dealt[c.number] = LABEL_TO_VALUE[c.label]
        start = time.perf_counter()
        events = watcher.process(frame, t)
        busy.append(time.perf_counter() - start)
        for event in events:
            session.handle(event)
        referee.watch(t, line.truth(moment), cards, events, watcher.places)
        if o.trace:
            there = [c for c in cards if c.round == o.trace]
            for c in there:
                state = (c.zone, c.hand, c.flat, c.resting, c.clear >= 0.85, tuple(round(v) for v in c.rank) if c.resting else "moving")
                if told.get(c.number) != state:
                    told[c.number] = state
                    print(f"{t:7.2f} #{c.number} {c.label}{c.suit} {c.zone} hand {c.hand} {'resting' if c.resting else 'moving'}{'' if c.flat else ' not flat'} clear {c.clear:.2f} at {tuple(round(v) for v in c.rank)}")
            for n in [n for n in told if n not in {c.number for c in there}]:
                print(f"{t:7.2f} #{n} gone"); del told[n]
            if there:
                for e in events:
                    print(f"{t:7.2f}            => {type(e).__name__} {getattr(e, 'label', '')} {getattr(e, 'zone', '')} {getattr(e, 'card_id', '')} {getattr(e, 'hands', '')} {getattr(e, 'total', '')} at {watcher.places.get(getattr(e, 'card_id', 0))}")
            if o.reads and o.reads[0] <= t <= o.reads[1]:
                seen_now = watcher.last_observation
                print(f"{t:7.2f} read:", [(c.label, round(c.confidence, 2), c.box.x, c.box.y) for c in (seen_now.cards if seen_now else ())])
            if o.picture and abs(t - o.picture) < 0.5 / o.fps:
                cv2.imwrite("/tmp/work/review15/a/out/picture.png", frame)
                print(f"{t:7.2f} picture written; read:", [(c.label, round(c.confidence, 2), tuple(c.box.__getattribute__(k) for k in "xywh")) for c in watcher.last_observation.cards])
        # What the panel shows against what lies there, when nothing has moved for 0.8 s.
        lie = tuple((c.number, tuple(round(v) for v in c.rank)) for c in cards) if cards and all(c.resting for c in cards) else ()
        still = still + 1 if lie and lie == lay else 0
        lay = lie
        if still == round(0.8 * o.fps):
            looked += 1
            there = {"mine": {}, "dealer": {}, "others": {}}
            for c in cards:
                if c.flat and c.face[2] > 0:
                    if str(c.zone) == "player":
                        there["mine"].setdefault(c.hand, []).append(LABEL_TO_VALUE[c.label])
                    else:
                        there["dealer" if str(c.zone) == "dealer" else "others"].setdefault(0, []).append(LABEL_TO_VALUE[c.label])
            real = [sorted(sorted(h) for h in there["mine"].values()), sorted(there["dealer"].get(0, [])), sorted(there["others"].get(0, []))]
            shown_now = [sorted(sorted(LABEL_TO_VALUE[c.label] for c in h.cards) for h in session.hand_views(lambda q: None) if h.cards),
                         sorted(LABEL_TO_VALUE[c.label] for c in session.dealer_cards), sorted(LABEL_TO_VALUE[c.label] for c in session.other_cards)]
            for name, a, b in zip(("mine", "dealer's", "others'"), real, shown_now):
                if a != b:
                    views[name] += 1
                    if len(different) < 6:
                        different.append(f"{t:.1f} s {name}: shown {b}, there {a}")
        for r in getattr(watcher._tracker, "_readings", ()):
            if getattr(getattr(r, "lately", None), "n", 0) == 45:
                stuck[r.latest.label] += 1
    score = referee.score()
    want, full = Counter(dealt.values()), full_shoe(rules.decks)
    got = Counter({v: full[v - 1] - left for v, left in enumerate(session.unseen, 1)})
    count = {"too many": dict(got - want), "missing": dict(want - got)}
    bad = {k: getattr(score, k) for k in KINDS if getattr(score, k)}
    if views:
        bad["shown wrongly at rest"] = f"{dict(views)} of {looked}"
        score.notes[:0] = different
    return seed, score, bad, {k: v for k, v in count.items() if v}, dict(stuck), sum(busy) / len(busy), max(busy), time.time() - begin


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int); p.add_argument("number", type=int)
    p.add_argument("--look", default="trainer"); p.add_argument("--split", action="store_true"); p.add_argument("--still", action="store_true")
    for name, kind, default in (("seats", int, None), ("stop", float, 0.0), ("drawn", float, 0.0), ("fps", float, 15.0), ("times", float, 1.0),
                                ("rounds", int, 4), ("speed", float, 1.0), ("delay", float, 0.6), ("seconds", float, 50.0), ("processes", int, 1), ("notes", int, 3),
                                ("since", int, 0), ("until", int, 0), ("trace", int, 0), ("picture", float, 0.0), ("skip", float, 0.0)):
        p.add_argument("--" + name, type=kind, default=default)
    p.add_argument("--size", type=int, nargs=2)
    flights.options(p)
    p.add_argument("--yesterday")
    p.add_argument("--reads", type=float, nargs=2)
    p.add_argument("--boxes", default="mock"); p.add_argument("--dealer-box", type=float, nargs=2)
    o = p.parse_args()
    begin, total, wrong, n, stuck, counts = time.time(), None, 0, 0, Counter(), Counter()
    with multiprocessing.Pool(o.processes) as pool:
        jobs = ((s, o) for s in range(o.first, o.first + o.number))
        for seed, score, bad, count, held, mean, worst, took in pool.imap_unordered(play, jobs) if o.processes > 1 else map(play, jobs):
            n += 1
            total = score if total is None else total + score
            stuck.update(held)
            counts["count wrong"] += bool(count)
            if bad or count:
                wrong += 1
                print(f"{seed} {bad} count {count} | " + "  ".join(score.notes[:o.notes]), flush=True)
            if time.time() - begin > o.seconds:
                break
        pool.terminate()
    print(f"{' '.join(sys.argv[1:])}: {n} games, {total.dealt} cards, {total.rounds} rounds (found {total.rounds_found}), {total.splits} splits; "
          f"{wrong} games not right, count wrong at the end in {counts['count wrong']}; {({k: getattr(total, k) for k in KINDS if getattr(total, k)})}; "
          f"never settled {dict(stuck)}; {1000 * mean:.0f} ms a picture, {time.time() - begin:.0f} s", flush=True)

"""One practice table in detail: every event, every number read, and what really lay there."""
import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
from totals_play import *
from blackjack_coach.vision.tracker import HandThere

def main(seed, seats, rounds, sure, animated, t0, t1, pictures):
    cv2.setNumThreads(2)
    scene = mock_scene(seed, seats=seats, rules=Rules(), shoes=1, rounds=rounds, animated=animated)
    line = scene.timeline
    print("style", scene.look.table.badge, scene.look.table.badge_place, line._badge_style)
    watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=15), Confused(sure))
    totals = watcher._totals
    weigh = totals._weigh
    labels, now = {}, [0.0]
    def spy(hand, look):
        out = weigh(hand, look)
        if t0 <= now[0] <= t1:
            print(f"{now[0]:7.2f}   weighed {hand.zone} {[labels.get(c) for c in hand.cards]} look {look.looks}: "
                  + ", ".join(f"{n.text!r}{'+' if printed._fits(n, hand) else '-'}{n.confidence:.2f}@{round(n.box.x)},{round(n.box.y)},{round(n.box.w)}x{round(n.box.h)}" for n in look.numbers))
        return out
    totals._weigh = spy
    referee = Referee()
    number, frame, last = 0, None, 0.0
    while line.finished_at is None or last <= line.finished_at + 2:
        t = number / 15; now[0] = t
        line.advance(t)
        if frame is None or line.moved(last, t):
            frame = scene.frame(t)
        events = watcher.process(frame, t)
        cards, truth = scene.cards_at(t), list(line.truth(t))
        notes = len(referee._score.notes)
        referee.watch(t, truth, cards, events, watcher.places)
        if t0 <= t <= t1:
            for x in truth: print(f"{t:7.2f} TRUTH {x.data}")
            for e in events:
                if isinstance(e, CardSeen): labels[e.card_id] = e.label; print(f"{t:7.2f} seen {e.card_id} {e.label} {e.zone} {e.confidence:.2f}{' ?' if e.needs_confirmation else ''}")
                elif isinstance(e, CardRelabelled): print(f"{t:7.2f} RELABEL {e.card_id} {labels.get(e.card_id)} -> {e.label} {e.total}"); labels[e.card_id] = e.label
                elif isinstance(e, HandTotal): print(f"{t:7.2f} TOTAL {e.total} of {[labels.get(i) for i in e.cards]} {e.cards}")
                else: print(f"{t:7.2f} {e}")
            for note in referee._score.notes[notes:]: print("        NOTE", note)
            if pictures and number % 15 == 0: cv2.imwrite(f"/tmp/work/v15/shots/debug_{t:.0f}.png", frame)
        else:
            for e in events:
                if isinstance(e, CardSeen): labels[e.card_id] = e.label
                elif isinstance(e, CardRelabelled): labels[e.card_id] = e.label
        number, last = number + 1, t
        if t > t1 + 1: break
    print(referee.score().notes)

if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2]), int(a[3]), float(a[4]), a[5] == "1", float(a[6]), float(a[7]), len(a) > 8)

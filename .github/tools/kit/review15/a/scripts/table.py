"""A table on a made-up screen, watched by the app's own code, with more to go wrong than in verify.moved_window.

It takes that check's game and adds: the look of the trainer at its real size, splits at every chance, other mishaps
(given as generators, one yield for each picture), and a comparison of everything that the panel shows with what was
dealt: whose cards they are and which of my hands they lie on, not only how many of each value.
"""
from __future__ import annotations

import logging, random, sys, time
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from blackjack_coach.app.session import GameSession
from blackjack_coach.interfaces import LABEL_TO_VALUE, Action, NewRound, CardSeen, Rect, RoundGoesOn, Rules, full_shoe
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision.mock import game as g
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene as real_mock_scene

RULES = Rules(decks=6, double_after_split=True, max_split_hands=4)
value = LABEL_TO_VALUE.__getitem__


def splitting(asked):
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)


class Play(mw._Game):
    def __init__(self, seed, mishap, *, rounds=3, trainer=True, animated=True, seats=None, policy=None, calm=False,
                 screen=(1920, 1080), size=None, **kind):
        self.the_seed = seed
        self.trainer, self.policy = trainer, policy or g.basic_strategy
        mw.SCREEN = screen
        mw.TABLE = size or ((1512, 806) if trainer else (1000, 640))
        mw.MISHAPS["mine"] = mw._Kind(mishap, **kind)
        self.fixed_seats = seats
        mw.mock_scene = self._scene_maker
        self.log, self.heard = [], []
        self.bad = []          # what was not as it should be, when everything was at rest
        self.round_cards = {}  # number -> card of the round on the table, as last seen
        self.round_number = 0
        self.new_rounds = 0
        self.stuck = Counter()
        import inspect
        self.new = "calm" in inspect.signature(mw._Game.__init__).parameters  # 1.4.0 has an older one
        super().__init__(mw.Table(seed, "mine", rounds, animated), **({"calm": calm} if self.new else {}))
        rules = RULES if trainer else Rules()
        self.session = GameSession(rules, manual=False)
        self._decks = rules.decks

    def _scene_maker(self, seed, *, seats, size, rounds, animated, decision_delay, times=1.0, **theirs):
        if self.fixed_seats is not None:
            seats = self.fixed_seats
        if not self.trainer:
            return real_mock_scene(seed, seats=seats, size=size, rounds=rounds, animated=animated,
                                   decision_delay=decision_delay, times=times)
        look = themed_look("trainer", seed=seed, seats=seats)
        return real_mock_scene(seed, look=look, seats=seats, size=size, rounds=rounds, animated=animated, rules=RULES,
                               decision_delay=decision_delay, times=times, policy=self.policy)

    # -- what is compared --

    def is_right(self):
        left = list(full_shoe(self._decks))
        for label in self.dealt:
            left[value(label) - 1] -= 1
        return tuple(left) == self.session.unseen

    def _play_on(self):
        super()._play_on()
        for card in self._scene.cards_at(self._played):
            if card.round != self.round_number:
                if card.round < self.round_number:
                    continue
                self.round_number, self.round_cards = card.round, {}
            self.round_cards[card.number] = card

    def real(self):
        hands = {}
        for c in self.round_cards.values():
            hands.setdefault((str(c.zone), c.hand if str(c.zone) == "player" else 0), []).append(value(c.label))
        mine = sorted(sorted(h) for (zone, _), h in hands.items() if zone == "player")
        return {"mine": mine, "dealer": sorted(hands.get(("dealer", 0), [])), "others": sorted(hands.get(("other", 0), []))}

    def shown(self):
        s = self.session
        return {
            "mine": sorted(sorted(value(c.label) for c in h.cards) for h in s.hand_views(lambda q: None) if h.cards),
            "dealer": sorted(value(c.label) for c in s.dealer_cards),
            "others": sorted(value(c.label) for c in s.other_cards),
        }

    if not hasattr(mw._Game, "_is_there"):
        def _is_there(self):
            return self.watch.region == Rect(*self.desktop.at, *mw.TABLE)

    def _compare(self):
        super()._compare()
        there = [c for c in self._scene.cards_at(self._played)]
        now = f"{self._pictures / mw.FPS:.1f} s"
        if not self.is_right():
            full = full_shoe(self._decks)
            got = Counter({v: full[v - 1] - n for v, n in enumerate(self.session.unseen, 1)})
            want = Counter(map(value, self.dealt))
            self.bad.append((now, "count", dict(got - want), "too many;", dict(want - got), "missing"))
        if not self._is_there():
            self.bad.append((now, "place", str(self.watch.region), "instead of", str(self.desktop.table)))
        if there and not self._busy and self.real() != self.shown():
            self.bad.append((now, "hands", self.shown(), "instead of", self.real()))
        watcher = self._watchers[-1]
        for r in watcher._tracker._readings:
            if (r.lately.n if hasattr(r.lately, "n") else len(r.lately)) > 30:
                self.stuck[r.latest.label] += 1

    def _hear(self, watch, name, thing):
        now = f"{self._pictures / mw.FPS:.1f}"
        if name == "trouble":
            self.log.append((now, "trouble", thing[:40]))
        elif name == "moved":
            self.log.append((now, "moved", str(thing)))
        elif hasattr(thing, "events"):
            for e in thing.events:
                self.new_rounds += isinstance(e, NewRound)
                self.new_rounds -= isinstance(e, RoundGoesOn)
            if thing.first_look:
                self.log.append((now, "first look", [e.label + str(e.zone)[0] for e in thing.events if isinstance(e, CardSeen)]))
            else:
                self.log.append((now, [type(e).__name__ + ":" + getattr(e, "label", "") for e in thing.events]))
        super()._hear(watch, name, thing)

    def report(self, verbose=False):
        ok = self.is_right() and not self.bad
        print(f"seed {self.the_seed}: {'ok ' if ok else 'BAD'} dealt {len(self.dealt)} counted {self.session.cards_seen}, "
              f"compared {self.compared}, wrong {self.wrong}, questions {self.questions}, chosen again {getattr(self, 'chosen', '-')}, "
              f"waited {[round(w, 1) for w in getattr(self, 'waited', [])]} stuck {dict(self.stuck)}", flush=True)
        for bad in self.bad[:4]:
            print("    ", *bad)
        if verbose:
            for line in self.log:
                print("      ", *line)
        return ok


def run(seed, mishap, verbose=False, **how):
    cv2.setNumThreads(1)
    game = Play(seed, mishap, **how)
    game.play()
    return game, game.report(verbose)

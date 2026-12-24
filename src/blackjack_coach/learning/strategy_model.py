"""The strategy challenger: small neural networks that have learnt what the maths engine works out.

There is one network per move. Its input describes the hand, the dealer's card and the make-up of the unseen
cards; its output is the expected value of that move. The best move is the one with the highest value.

``Challenger`` turns that into advice for the app. Only the EVs and the choice are its own. Next-card odds,
bust chance and the dealer's chances are arithmetic, so they come from the maths engine. The engine also
answers wherever the challenger was not trained: other table rules, or deeper in the shoe.

A model file holds plain numbers and text (numpy's .npz, read with pickle switched off), so opening one can
never run code.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..interfaces import (
    Action,
    Advice,
    Counts,
    EdgeEstimate,
    HandQuery,
    Rules,
    StrategyEngine,
    full_shoe,
    hand_total,
    legal_actions,
)

FORMAT = 1

#: The moves that have a network. Giving up a hand is always worth exactly -0.5.
LEARNT: tuple[Action, ...] = (Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT)

# Layout of the network's input.
_DEALER = 0  # dealer's card, one place per value
_HARD = _DEALER + 10  # hard totals 4 to 20
_SOFT = _HARD + 17  # soft totals 12 to 20
_PAIR = _SOFT + 9  # value of a pair
_CARDS = _PAIR + 10  # share of each value among the unseen cards, compared with a full shoe
_DEPTH = _CARDS + 10
_SPLIT = _DEPTH + 1
_HANDS = _SPLIT + 1
WIDTH = _HANDS + 1


def encode(q: HandQuery, decks: int) -> np.ndarray:
    """What the networks get to see of a decision. Every number is of the order of 1."""
    x = np.zeros(WIDTH)
    total, soft = hand_total(q.cards)
    x[_DEALER + q.dealer_up - 1] = 1.0
    x[_SOFT + total - 12 if soft else _HARD + total - 4] = 1.0
    if len(q.cards) == 2 and q.cards[0] == q.cards[1]:
        x[_PAIR + q.cards[0] - 1] = 1.0
    full = np.array(full_shoe(decks), float)
    unseen = np.array(q.unseen, float)
    # The fewer decks, the further the shares stray from normal; the root evens that out.
    x[_CARDS : _CARDS + 10] = (unseen / unseen.sum() - full / full.sum()) * 18.0 * decks**0.5
    x[_DEPTH] = full.sum() / unseen.sum() - 1.0
    x[_SPLIT] = q.from_split
    x[_HANDS] = (q.hands_in_play - 1) / 3.0
    return x


@dataclass(frozen=True)
class Network:
    """Layers of tanh units and one plain output."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def __call__(self, x: np.ndarray) -> float:
        *hidden, (last, offset) = zip(self.weights, self.biases, strict=True)
        for w, b in hidden:
            x = np.tanh(x @ w + b)
        return (x @ last + offset).item()


@dataclass(frozen=True)
class StrategyModel:
    """The networks, and what they were trained for."""

    rules: Rules
    networks: Mapping[Action, Network]
    #: The training never saw a shoe with fewer unseen cards than this.
    fewest_unseen: int
    #: How it was trained and how well it did there; for people, not for the program.
    about: Mapping[str, Any] = field(default_factory=dict)

    def knows(self, q: HandQuery, rules: Rules) -> bool:
        """Whether the training covered decisions like this one."""
        return (
            rules == self.rules
            and sum(q.unseen) >= self.fewest_unseen
            and all(a in self.networks or a is Action.SURRENDER for a in legal_actions(q, rules))
        )

    def evs(self, q: HandQuery) -> dict[Action, float]:
        """Estimated EV of every legal move."""
        x = encode(q, self.rules.decks)
        return {
            action: -0.5 if action is Action.SURRENDER else self.networks[action](x)
            for action in legal_actions(q, self.rules)
        }

    def save(self, path: Path) -> None:
        """Write the file in one step, so that there is never half a model."""
        about = {
            "format": FORMAT,
            "rules": asdict(self.rules),
            "fewest_unseen": self.fewest_unseen,
            "layers": {str(action): len(net.weights) for action, net in self.networks.items()},
            "about": dict(self.about),
        }
        arrays: dict[str, np.ndarray] = {"about": np.array(json.dumps(about))}
        for action, net in self.networks.items():
            for n, (w, b) in enumerate(zip(net.weights, net.biases, strict=True)):
                arrays[f"{action}_weights_{n}"], arrays[f"{action}_biases_{n}"] = w, b
        path = Path(path)
        unfinished = path.with_name(path.name + ".tmp")
        with open(unfinished, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(unfinished, path)

    @classmethod
    def load(cls, path: Path) -> StrategyModel:
        """Raises FileNotFoundError if there is none, ValueError if the file cannot be used."""
        return cls.parse(Path(path).read_bytes(), path)

    @classmethod
    def parse(cls, data: bytes, path: Path) -> StrategyModel:
        """The model in ``data``, which was read from ``path``."""
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                known = json.loads(str(arrays["about"]))
                if known["format"] != FORMAT:
                    raise ValueError(f"format {known['format']}, expected {FORMAT}")
                networks = {
                    Action(name): _checked(
                        [arrays[f"{name}_weights_{n}"] for n in range(layers)],
                        [arrays[f"{name}_biases_{n}"] for n in range(layers)],
                    )
                    for name, layers in known["layers"].items()
                }
            return cls(Rules(**known["rules"]), networks, known["fewest_unseen"], known["about"])
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OSError,
            EOFError,
            zipfile.BadZipFile,
        ) as why:
            raise ValueError(f"{path} is not a usable challenger: {why}") from why


def _checked(weights: list[np.ndarray], biases: list[np.ndarray]) -> Network:
    width = WIDTH
    for w, b in zip(weights, biases, strict=True):
        if w.ndim != 2 or w.shape[0] != width or b.shape != (w.shape[1],):
            raise ValueError("the layers do not fit together")
        if not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("some weights are not finite")
        width = w.shape[1]
    if width != 1:
        raise ValueError("the last layer must have one output")
    return Network(weights, biases)


class Challenger:
    """A ``StrategyEngine`` whose choices come from a ``StrategyModel``."""

    def __init__(self, model: StrategyModel, engine: StrategyEngine) -> None:
        self.model = model
        self._engine = engine

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        began = perf_counter()
        facts = self._engine.advise(q, rules)
        if not self.model.knows(q, rules):
            return facts
        # With only one legal move there is nothing to judge, and its EV is a fact as well.
        evs = self.model.evs(q) if len(facts.evs) > 1 else dict(facts.evs)
        return replace(
            facts,
            best=max(evs, key=evs.__getitem__),
            evs=evs,
            source="challenger",
            compute_ms=(perf_counter() - began) * 1000.0,
        )

    def next_round_edge(self, unseen: Counts, rules: Rules) -> EdgeEstimate:
        return self._engine.next_round_edge(unseen, rules)

    def warm_up(self, rules: Rules) -> None:
        self._engine.warm_up(rules)

"""Every word and number of the review of the mistakes. Pure functions without Qt, like ``wording`` for the panel."""

from __future__ import annotations

import math
from datetime import datetime

from ..interfaces import Action, DecisionRecord, Guess, Habit, Review, hand_total
from .wording import DONE, MOVE_NAMES, UNKNOWN, Call, Tone, dealers, guess_line, signed, situation

_DOING = {
    Action.HIT: "hitting",
    Action.STAND: "standing",
    Action.DOUBLE: "doubling",
    Action.SPLIT: "splitting",
    Action.SURRENDER: "surrendering",
}


def is_insurance(record: DecisionRecord) -> bool:
    """Whether it was about insurance. To decline it is then written down as standing."""
    return Action.INSURANCE in record.evs


# -- The totals --


def share(review: Review | None) -> str:
    """How many of the moves were the best ones, in percent. Never all of them if one was not."""
    if review is None or not review.decisions:
        return UNKNOWN
    if review.best == review.decisions:
        return "100%"
    return f"{math.floor(1000 * review.best / review.decisions) / 10:.1f}%"


def moves(review: Review | None) -> str:
    if review is None or not review.decisions:
        return ""
    were = "move was" if review.decisions == 1 else "moves were"
    return f"{review.best:,} of {review.decisions:,} {were} best"


def given_up(review: Review | None) -> str:
    if review is None or not review.decisions:
        return UNKNOWN
    return "<0.01" if 0 < review.ev_lost < 0.005 else f"{review.ev_lost:,.2f}"


def nothing_here(review: Review | None, *, logging: bool, unreadable: bool = False) -> str:
    """Why there is no list of mistakes."""
    if unreadable:
        return "The log of your moves cannot be read. Open this window again to try once more."
    if review is None:
        return "Reading the log."
    if review.habits or review.worst:
        return ""
    if review.decisions:
        return "Not one mistake. There is nothing to practise."
    if not logging:
        return "Your moves are not being logged. Turn on \u201cLog my decisions and what they cost\u201d in the settings."
    return "No move is on file yet. Your moves show up here once their round has ended."


# -- The lists --


def name(habit: Habit) -> str:
    """Such as "Hard 16 against 10"."""
    if habit.hand == "insurance":
        return "Insurance"
    return f"{habit.hand[0].upper()}{habit.hand[1:]} against {dealers(habit.dealer_up)}"


def swap(chosen: Action, best: Action) -> tuple[str, str, str]:
    """What was done and what would have been right, with the words between them."""
    if Action.INSURANCE in (chosen, best):  # there are only two ways, so the wrong one says it all
        return ("Took insurance" if chosen is Action.INSURANCE else "Declined insurance"), "", ""
    return DONE[chosen].capitalize(), "instead of", _DOING[best]


def often(times: int) -> str:
    return {1: "once", 2: "twice"}.get(times, f"{times:,} times")


def cost(ev_lost: float) -> str:
    return "<0.001" if ev_lost < 0.0005 else f"{ev_lost:,.3f}"


def day(t: float) -> str:
    when = datetime.fromtimestamp(t)
    return f"{when.day} {when:%b}"


# -- The practice --


def practise(hands: int) -> str:
    return "Practise this hand" if hands == 1 else f"Practise these {hands} hands"


def place(number: int, hands: int) -> str:
    return "One hand" if hands == 1 else f"Hand {number} of {hands}"


def ask(record: DecisionRecord) -> Call:
    """The question, without a hint at the answer."""
    total, soft = hand_total(record.cards)
    if is_insurance(record):
        return Call("Insurance?", f"You have {total} against {dealers(record.dealer_up)}", Tone.ACT)
    return Call("Your move?", situation(total, soft, record.dealer_up), Tone.ACT)


def around(record: DecisionRecord) -> str:
    """What else the best move depends on."""
    known = [f"True count {signed(record.true_count, 1)}"]
    if "decks" in record.rules:
        known.append(f"{record.rules['decks']} deck{'' if record.rules['decks'] == 1 else 's'}")
    if "hit_soft_17" in record.rules:
        known.append(f"dealer {'hits' if record.rules['hit_soft_17'] else 'stands on'} soft 17")
    return ", ".join(known) + (". Hand after a split" if record.from_split else "")


def guess(record: DecisionRecord, chosen: Action) -> Guess:
    """An answer, judged by what was known when the hand was played."""
    return Guess(chosen, record.best, max(0.0, record.evs[record.best] - record.evs[chosen]))


def answer(record: DecisionRecord, guess: Guess) -> Call:
    """The best move, and how good the one was that the user has named."""
    if not is_insurance(record):
        ev = signed(record.evs[record.best], 3)
        return Call(MOVE_NAMES[record.best], guess_line(guess), Tone.MOVE, record.best, ev)
    take = record.best is Action.INSURANCE
    said = f"You said {'yes' if guess.chosen is Action.INSURANCE else 'no'}."
    better = f"{'Taking' if take else 'Skipping'} it is {cost(guess.cost)} better."
    return Call(
        "Take insurance" if take else "Skip insurance",
        f"{said} {'That is best.' if guess.chosen is guess.best else better}",
        Tone.ACT if take else Tone.QUIET,
    )


def back_then(record: DecisionRecord, times: int) -> str:
    """What the user did at the table, or said when they were tested: the log does not tell these apart."""
    if is_insurance(record):
        move = "take it" if record.chosen is Action.INSURANCE else "decline it"
    else:
        move = MOVE_NAMES[record.chosen].lower()
    return (
        f"On {day(record.t)} you chose to {move}."
        if times == 1
        else f"So far you chose to {move} {often(times)}."
    )


#: When the user says that the cards of a hand were read wrong.
MISREAD = "Then this was no mistake of yours. The next click takes the round out of the log for good."


def score(right: int, hands: int) -> str:
    """How many were right when they were first asked."""
    if hands == 1:
        return "Right first time" if right else "Not right yet"
    return f"{f'All {hands}' if right == hands else f'{right} of {hands}'} right first time"

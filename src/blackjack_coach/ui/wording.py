"""Every word and number the panel shows, worked out from a ``PanelState``.

Pure functions without Qt, so that what the user reads can be tested without a window. The widgets only
decide where it goes and how it looks.

The panel always answers one question first: *what do I do now?* During a hand that is the best move,
between rounds it is the bet. That answer is the ``Call``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum, auto

from ..interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    BetAdvice,
    CorrectCard,
    DecisionRecord,
    Guess,
    HandView,
    Level,
    Mode,
    PanelState,
    TotalQuestion,
    Zone,
    hand_total,
    value_label,
)

#: A real minus sign: as wide as a plus, so columns of signed numbers line up.
MINUS = "\u2212"
#: Stands where a number is not known yet.
UNKNOWN = "\u2013"

MOVE_NAMES: dict[Action, str] = {
    Action.HIT: "Hit",
    Action.STAND: "Stand",
    Action.DOUBLE: "Double",
    Action.SPLIT: "Split",
    Action.SURRENDER: "Surrender",
    Action.INSURANCE: "Insurance",
}

#: What a move is called once it has been made.
DONE: dict[Action, str] = {
    Action.HIT: "hit",
    Action.STAND: "stood",
    Action.DOUBLE: "doubled",
    Action.SPLIT: "split",
    Action.SURRENDER: "surrendered",
}


# -- Numbers --


def signed(value: float, decimals: int) -> str:
    """+0.679, −0.516, and 0.000 without a sign."""
    text = f"{abs(value):.{decimals}f}"
    if float(text) == 0:
        return text
    return ("+" if value > 0 else MINUS) + text


def percent(chance: float) -> str:
    return f"{100 * chance:.1f}%"


def signed_percent(share: float) -> str:
    return signed(100 * share, 2) + "%"


def money(amount: float) -> str:
    return f"{amount:,.0f}" if float(amount).is_integer() else f"{amount:,.2f}"


def _margin(gap: float) -> str:
    return "under 0.001" if 0 < gap < 0.0005 else f"{gap:.3f}"


# -- The options and what each one costs --


@dataclass(frozen=True, slots=True)
class Option:
    action: Action
    ev_text: str
    #: EV given up against the best option, in bets. 0 for the best one.
    loss: float
    loss_text: str


def options(advice: Advice | DecisionRecord) -> tuple[Option, ...]:
    """All legal moves, best first."""
    top = advice.evs[advice.best]
    ranked = sorted(advice.evs.items(), key=lambda item: (item[0] is not advice.best, -item[1]))
    rows = []
    for action, ev in ranked:
        loss = max(0.0, top - ev)
        if action is advice.best:
            loss_text = "best"
        else:
            margin = _margin(loss)
            loss_text = margin if margin.startswith("under") or loss == 0 else MINUS + margin
        rows.append(Option(action, signed(ev, 3), loss, loss_text))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class InsuranceLine:
    text: str
    ev_text: str
    take: bool


#: From this true count on, either way, it is the count that makes the difference to basic strategy.
_COUNT_SPEAKS = 1.0


def why_line(advice: Advice | None, true_count: float) -> str:
    """Why the best move here is not what basic strategy does with this hand. Nothing where the two agree."""
    if advice is None or advice.basic is None or advice.basic is advice.best:
        return ""
    reason = f"Count {signed(true_count, 1)}" if abs(true_count) >= _COUNT_SPEAKS else "These cards"
    return f"Basic strategy: {MOVE_NAMES[advice.basic].lower()}. {reason}: {MOVE_NAMES[advice.best].lower()}."


def guess_line(guess: Guess) -> str:
    """Test me: what the user said, and whether that was right."""
    said, best = f"You said {MOVE_NAMES[guess.chosen].lower()}.", MOVE_NAMES[guess.best]
    if guess.chosen is guess.best:
        return f"{said} That is best."
    return f"{said} {best} is {'no' if guess.right else _margin(guess.cost)} better."


def insurance_line(advice: Advice | None) -> InsuranceLine | None:
    """The side bet, only when it is on offer."""
    if advice is None or advice.insurance_ev is None:
        return None
    take = advice.insurance_ev > 0
    return InsuranceLine("Take insurance" if take else "Skip insurance", signed(advice.insurance_ev, 3), take)


# -- Holding steady while the engine works --


class AdviceMemory:
    """Remembers the advice shown for each hand until its cards change.

    Every card dealt to somebody else changes the shoe a little and sends the engine back to work, although
    the decision is still the same. Blanking the panel each time would make it blink all through a round, so
    the last answer for the *same cards against the same dealer card* stays, marked as being refreshed. As
    soon as the hand or the dealer's card changes, the old answer is gone.
    """

    def __init__(self) -> None:
        self._shown: dict[tuple, Advice] = {}

    def update(self, state: PanelState) -> None:
        kept = {}
        for hand in state.hands:
            key = _situation(hand, state)
            answer = hand.advice or (self._shown.get(key) if hand.pending else None)
            if answer is not None:
                kept[key] = answer
        self._shown = kept

    def advice(self, hand: HandView, state: PanelState) -> tuple[Advice | None, bool]:
        """(what to show for this hand, whether it is being refreshed)."""
        if hand.advice is not None:
            return hand.advice, False
        return self._shown.get(_situation(hand, state)), True


def _situation(hand: HandView, state: PanelState) -> tuple:
    mine = tuple(LABEL_TO_VALUE[c.label] for c in hand.cards)
    up = LABEL_TO_VALUE[state.dealer[0].label] if state.dealer else None
    return mine, up, hand.from_split, len(state.hands)


# -- The call: what to do now --


class Tone(Enum):
    """How the call is painted. A colour always means a move; paper means "this needs you"."""

    MOVE = auto()
    ACT = auto()
    QUIET = auto()


@dataclass(frozen=True, slots=True)
class Call:
    word: str
    detail: str
    tone: Tone = Tone.QUIET
    action: Action | None = None
    ev_text: str = ""
    #: The numbers belong to a moment ago and are being refreshed.
    stale: bool = False
    #: ``detail`` is the status message, so there is no need to repeat it at the bottom of the panel.
    says_status: bool = False
    #: It hangs on cards that may have been misread.
    doubtful: bool = False
    #: ``detail`` in fewer words, for when there is no room for all of it.
    short: str = ""


def active_number(state: PanelState) -> int:
    """Position of the hand being played; only meaningful when there is one."""
    return min(state.active_hand, len(state.hands) - 1)


def hand_name(number: int, hands: int) -> str:
    """Two split hands are told apart by where they lie on the table, more of them are numbered from the left."""
    return ("Left", "Right")[number] if hands == 2 else f"Hand {number + 1}"


def _hand_named(number: int, hands: int) -> str:
    """The same as a few words of a sentence: "left hand", "hand 3"."""
    name = hand_name(number, hands)
    return f"{name.lower()} hand" if hands == 2 else name.lower()


def call_for(state: PanelState, memory: AdviceMemory) -> Call:
    """The one thing to do now. ``memory`` must have been updated with this state."""
    if state.paused:
        watching = state.mode is Mode.SCREEN
        return Call(
            "Paused", "Cards on the table are not being followed" if watching else "Press play to go on"
        )
    if state.shuffle_now and state.round_done:  # before the next card, which starts the next round
        return _call_between_rounds(state)
    if state.hands:
        return _call_for_hand(active_number(state), state, memory)
    if state.dealer or state.others:
        return Call("Dealing", _missing_card(None, state))
    return _call_between_rounds(state)


def _call_for_hand(number: int, state: PanelState, memory: AdviceMemory) -> Call:
    hand = state.hands[number]
    match hand.status:
        case "blackjack":
            return Call("Blackjack", "Nothing to decide")
        case "21":
            return Call("21", "Nothing to decide")
        case "bust":
            return Call("Bust", f"{hand.total} is over 21")
        case "done":
            return Call("Done", guess_line(hand.guess) if hand.guess else "No more moves on this hand")
        case "waiting" if hand.guess and not hand.guess.right:
            return Call("Dealing", guess_line(hand.guess))
        case "waiting":
            return Call("Dealing", f"{'Good split. ' if hand.guess else ''}{_missing_card(number, state)}")
    situation, which = _situation_text(hand, state), ""
    if len(state.hands) > 1:
        which = f"{_capital(_hand_named(number, len(state.hands)))}: "
        situation = which + situation
    advice, stale = memory.advice(hand, state)
    if advice is None:
        if hand.pending:
            return Call("Thinking", situation)
        return Call("No advice", "The maths engine did not answer")
    decisive = (*hand.cards, *state.dealer[:1])
    if any(card.unsure for card in decisive):
        doubt = "check the marked card"
    elif not {card.card_id for card in decisive}.isdisjoint(state.doubted):
        doubt = "check the cards"  # the table says that the hand makes something else
    else:
        doubt = ""
        if hand.guess is not None:
            situation = guess_line(hand.guess)
    doubts = {}
    if doubt:
        situation += f", {doubt}"
        doubts = {"doubtful": True, "short": f"{which}{doubt}" if which else _capital(doubt)}
    if hand.hidden:
        return Call("Your move?", situation, Tone.ACT, **doubts)
    ev_text = signed(advice.evs[advice.best], 3)
    return Call(MOVE_NAMES[advice.best], situation, Tone.MOVE, advice.best, ev_text, stale, **doubts)


def with_insurance(call: Call, line: InsuranceLine | None) -> Call:
    """The call of the small panel, which has no line of its own for the side bet. It comes before the move."""
    if line is None:
        return call
    return _with_sentence(call, f"{line.text}{' first' if line.take else ''}")


def with_warning(call: Call, state: PanelState) -> Call:
    """The call of the small panel while a question takes the place of the line in which a warning is shown. Its first
    sentence says what is wrong."""
    if state.level not in (Level.WARN, Level.ERROR) or not state.status or call.says_status:
        return call
    sentence = state.status.split(". ")[0].rstrip(".")
    return _with_sentence(call, sentence, re.split(r": | \(", sentence)[0])


def _with_sentence(call: Call, sentence: str, short: str = "") -> Call:
    """Says this first. For ``short``, the details may be left out."""
    return replace(
        call, detail=f"{sentence}. {call.detail}", short=f"{short or sentence}. {call.short or call.detail}"
    )


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _call_between_rounds(state: PanelState) -> Call:
    if state.level is Level.ERROR:
        return Call("Needs attention", status_text(state), says_status=True)
    if state.level is Level.BUSY:
        return Call("Getting ready", status_text(state), says_status=True)
    if state.shuffle_now:
        reason = f"Count {signed(state.true_count, 1)} and you are alone."
        return Call("Shuffle", f"{reason} Start a new shoe, then press Shuffle.", Tone.ACT)
    if state.bet is not None:
        if state.bet.sit_out:
            return Call("Sit out", _reason(state.bet))
        return Call(f"Bet {money(state.bet.stake)}", _reason(state.bet), Tone.ACT)
    if state.edge_pending:
        return Call("Thinking", "Working out the next bet")
    if state.mode is Mode.MANUAL:
        return Call("Ready", "Enter the first card on the pad")
    return Call("Ready", "Waiting for the first card")


def _reason(bet: BetAdvice) -> str:
    """Why this bet, without repeating the call above it, and with the minus sign used everywhere else."""
    text = bet.reason.removesuffix("Sit this one out.").strip()
    return re.sub(r"(?<!\w)-(?=\d)", MINUS, text or bet.reason)


def _missing_card(number: int | None, state: PanelState) -> str:
    """Which card comes next, in the order of the deal: mine, the dealer's, mine."""
    if number is None:
        missing = "your first card"
    elif state.hands[number].from_split:
        article = "the " if len(state.hands) == 2 else ""
        missing = f"a card for {article}{_hand_named(number, len(state.hands))}"
    elif not state.dealer:
        missing = "the dealer's card"
    else:
        missing = "your second card"
    return f"Enter {missing}" if state.mode is Mode.MANUAL else f"Waiting for {missing}"


def _situation_text(hand: HandView, state: PanelState) -> str:
    return situation(hand.total, hand.soft, LABEL_TO_VALUE[state.dealer[0].label] if state.dealer else None)


def situation(total: int, soft: bool, up: int | None) -> str:
    """A hand, and the dealer's card if there is one yet: "Soft 18 against an ace"."""
    mine = f"Soft {total}" if soft else str(total)
    return mine if up is None else f"{mine} against {dealers(up)}"


def dealers(up: int) -> str:
    return "an ace" if up == 1 else str(up)


# -- Everything else --


def guidance(state: PanelState) -> str:
    """What to know before the first card, shown where the options will be."""
    if state.hands or state.dealer or state.others:
        return ""
    if state.mode is Mode.MANUAL:
        return (
            "Enter every card you see: yours, the dealer's and everybody else's, on the pad or with + below. "
            "Each one makes the odds more exact."
        )
    return (
        "Cards are picked up as soon as they lie on the table. Click a card here to correct it, "
        "or + to add one it missed."
    )


def pad_echo(state: PanelState, *, insurance: bool = False) -> str:
    """What has been entered so far, in a few words: the answer to "did it take my card?".

    A key may stand beside it: "Next hand" at a split, "Insured" while there is ``insurance``. The line is then
    shortened by what the user knows anyway, never by the cards just entered.
    """
    count = len(state.others)
    others = f"{count} other{'' if count == 1 else 's'}" if count else ""
    tight = count > 0 and (insurance or len(state.hands) > 1)
    table = _done_echo(state) if state.round_done and state.dealer else _table_echo(state, tight)
    return ", ".join(part for part in (table, others) if part) or "Nothing dealt yet"


def _done_echo(state: PanelState) -> str:
    """The dealer can take no more cards: the next card typed starts a new round."""
    dealer = hand_total(LABEL_TO_VALUE[c.label] for c in state.dealer)[0]
    if len(state.hands) == 1:
        return f"Done: {state.hands[0].total} against {dealer}"
    return f"Done: dealer {dealer}"


def _table_echo(state: PanelState, tight: bool) -> str:
    """My cards and the dealer's, as totals. Once the dealer draws, theirs is the one that changes."""
    dealer = [LABEL_TO_VALUE[c.label] for c in state.dealer]
    drawn = hand_total(dealer)[0] if len(dealer) > 1 else None
    if not state.hands:
        return f"Dealer {drawn or state.dealer[0].label}" if dealer else ""
    mine = state.hands[active_number(state)]
    if len(state.hands) > 1:
        if drawn:
            return f"Dealer {drawn}"
        number, hands = active_number(state), len(state.hands)
        if tight:
            return f"{hand_name(number, hands)}: {mine.total}"
        named = _hand_named(number, hands)
        of_all = "" if hands == 2 else f" of {hands}"
        return f"{_capital(named)}{of_all}: {mine.total}"
    if not dealer:
        return f"You {mine.total}"
    if drawn:
        return f"{mine.total} against {drawn}"
    return str(mine.total) if tight else _situation_text(mine, state)


# -- Questions --


def a_card(label: str) -> str:
    """ "a 5", "an 8", "an ace" """
    return {"A": "an ace", "8": "an 8"}.get(label, f"a {label}")


@dataclass(frozen=True, slots=True)
class Ask:
    title: str
    reason: str
    yes: str  # what the key for it says. Empty: there is none


_WHOSE = {Zone.PLAYER: "Your", Zone.DEALER: "The dealer's", Zone.OTHER: "Another player's"}
OPEN = "Open the full panel"


def about_total(question: TotalQuestion, *, small: bool = False) -> Ask:
    """The table prints another total than these cards make. The ``small`` panel does not show them."""
    labels = [card.label for card in question.cards]
    values = [LABEL_TO_VALUE[label] for label in labels]
    hard, (best, soft) = sum(values), hand_total(values)
    cards = labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} and {labels[-1]}"
    makes = f"{hard}/{best}" if soft else f"{hard}"
    if question.past:
        fact = f"{_WHOSE[question.zone]} {cards} made {makes} in the last round."
    else:
        fact = f"{_WHOSE[question.zone]} {cards} make{'' if len(labels) > 1 else 's'} {makes}."
    match question.fix:
        case AddCard(value=value):
            card = a_card(value_label(value))
            guess, yes = f"Was {card} missed?", f"Add {card}"
        case CorrectCard(card_id=i, label=label):
            was = next((card.label for card in question.cards if card.card_id == i), "card")
            was = "ace" if was == "A" else was
            if label is None:
                guess, yes = f"Was the {was} counted twice?", "Take it out"
            else:
                guess, yes = f"Is the {was} {a_card(label)}?", f"It is {a_card(label)}"
        case None if question.past:
            where = (
                "change it under Last round in the full panel" if small else "click Last round to change it"
            )
            guess, yes = f"If that is wrong, {where}.", OPEN if small else ""
        case None:
            where = "in the full panel" if small else "above"
            guess, yes = f"If one of these cards is wrong, click it {where}.", OPEN if small else ""
    return Ask(f"The table {'said' if question.past else 'says'} {question.total}", f"{fact} {guess}", yes)


def edge_text(state: PanelState) -> str:
    return UNKNOWN if state.edge is None else signed_percent(state.edge.edge)


def bet_text(state: PanelState) -> str:
    if state.bet is None:
        return UNKNOWN
    return "Sit out" if state.bet.sit_out else money(state.bet.stake)


def heat_text(state: PanelState) -> str:
    """Hot: the cards left favour the player. It is about the shoe, not about how the last hands went."""
    if state.edge is None:
        return UNKNOWN
    return "Hot" if state.edge.edge > 0 else "Cold"


def balance_text(state: PanelState) -> str:
    return money(round(state.balance, 2))


def stake_text(state: PanelState) -> str:
    return money(round(state.stake, 2)) if state.stake else UNKNOWN


def last_text(state: PanelState) -> str:
    """What the last round won or lost."""
    if state.last_round is None:
        return UNKNOWN
    if state.last_round.net is None:
        return "unclear"
    net = round(state.last_round.net, 2)
    if not net:
        return "even"
    return ("+" if net > 0 else MINUS) + money(abs(net))


def decisions_text(state: PanelState) -> str:
    if state.test_me:
        right, answers = state.score
        return f"Test me: {right:,} of {answers:,} right" if answers else "Test me: say what you would do"
    n = state.decisions_logged
    if n == 0:
        return "No decisions logged yet"
    return f"{n:,} decision{'' if n == 1 else 's'} logged, {state.ev_lost:.2f} bets given up"


def footer_status(state: PanelState, call: Call) -> str:
    """The status line, unless the call already says the same."""
    text = status_text(state)
    return "" if call.says_status or text == call.word else text


def small_status(state: PanelState, call: Call, why: str) -> str:
    """The small panel has one line for this: a message, or ``why`` the best move is not basic strategy."""
    return footer_status(state, call) if state.status or state.paused or not why else why


def status_text(state: PanelState) -> str:
    if state.status:
        return state.status
    if state.paused:
        return "Paused"
    return "Cards are entered by hand" if state.mode is Mode.MANUAL else "Watching the table"

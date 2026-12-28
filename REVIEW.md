# Independent review

A reviewer that had written none of the code went through everything that changed since version 1.0.6 (other
players, cards on their side, splits and the bankroll) and tried to break it. It then went back over the fixes five
times. The final checks found three more faults, and a second fresh reviewer, who went over their fixes, found three
more. Each fix has a test that failed without it.

"Already there" means that version 1.0.6 showed the same fault.

## First round: 13 problems and 4 small points

### Critical

| # | What you would have seen | Already there | Fixed |
|---|---|---|---|
| 1 | Your J or Q was given to another player, so your hand was a card short | no | yes: a J and a Q read taller because of their tails, and are compared accordingly |
| 2 | Split hands reaching beyond your box were counted twice when nobody else sat at the table | yes | yes, after three rounds with nobody else at the table |
| 3 | With three or four hands a new card could join the hand next to the right one | yes | in the cases found; see "Still not right" below |
| 4 | The bet written down was not the one the panel had shown | no | yes |
| 5 | A bet that you typed was thrown away after undo, a popup or a new look at the table | no | yes |
| 6 | A sixth card was not counted when other players sat at the table | yes | yes |

### Important

| # | What you would have seen | Already there | Fixed |
|---|---|---|---|
| 7 | Restarting could count the same round twice | no | yes |
| 8 | A popup over the table forgot "I did: Surrender" | no | yes |
| 9 | The answer to "What did you bet?" could land on the next round | no | yes |
| 10 | Changing the rules rewrote the money of past rounds | no | yes |
| 11 | A double was missed when its card had the same rank as the card before | no | yes |
| 12 | Which split hand is played first was forgotten at every shuffle | no | yes, also over restarts |
| 13 | A dealer's card covered just as you split made the pair count twice | yes | yes |

### Small points

| What you would have seen | State |
|---|---|
| A balance below zero was forgotten on restart | fixed |
| Typing 0 as the bet recorded the smallest bet | fixed |
| Doubles with three or four hands are not seen on the practice table, which has no room to lay the card on its side | open: press **I did: Double** |
| A restart in the middle of a round forgets a bet that you typed | open: type it again |

## The later rounds

All of them were about one thing: a card that lies half under another, or has just moved, being counted twice or
not at all. Some faults had been made by the fix before, so the reviewer went back each time. Its last report found
four that are still open, and the second reviewer added one (the last row below), so five are **still open**. The first says that
each of the first four needs two unlikely things at once, that it saw none of them on pictures of a screen without
making it happen on purpose, and that it would not hold the release for them. The fifth needs a table that draws split
hands smaller, which the practice table does not do.

| What goes wrong | Already there | How likely |
|---|---|---|
| What is left to see of a covered card is counted as well, in a hand of three or more cards that moves over while the card on top is not read for a fifth of a second | no | rare |
| The same, when the card that lands on top is not read for more than a quarter of a second | no | very rare |
| A card that moves while it cannot be read, as an equal card is dealt, is counted twice | yes | very rare |
| A covered card that is read as another value stays counted after its hand moves | yes | very rare |
| Split hands that a table draws about a fifth smaller, with a J or a Q among them, are taken for another player's | no | only at such a table |

If the panel shows a card that is not there, click it and pick **Not a card**.

## Still not right, measured on the practice table

These come from 4,000 simulated rounds in which the reading itself was perfect, with many more splits than usual.

* **Without dealing animation and with other players shown, many of their cards are missed:** between 4 and 7 rounds
  in 10 have one. Version 1.0.6 does the same. With no other players it is 1 round in 100. Keep the animation on, or
  hide the other players.
* **With three or four hands of your own**, about 6 such rounds in 100 end with a card in the wrong hand or missing.
  With one or two hands it is less than 1 in 1,000.

## Version 1.2.0: cards added by hand

A reviewer that had written none of it went over this part three times, with made-up tables, random sequences and
the real tracker. The first two passes found faults that changed the count or the bet; they are fixed, each with a
test. The third found one (choosing the table again could lose a typed card), fixed the same way. Left as they are:

* After a window has covered the table, a typed card and an equal card that lay completely under another can be
  counted once too often. It takes three coincidences.
* The question "The card you added?" about another player's card can be lost if the screen counts the table anew
  over several pictures before it takes the old cards back. If the two were one card, the count is one high.
* Answering "which card is this?" can take in a card that was typed separately. The panel asks about it.
* The first Undo after a typed card was found on the screen takes back the screen's card, so nothing seems to change.

## Not covered by the review

No real simulator and no real screen, only the practice table. The review did not measure how often 2, 3 and 5 are
confused, or judge the look of the panel.

Open critical bugs: 5

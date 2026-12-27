# Independent review

A reviewer that had written none of the code went through everything that changed since version 1.0.6 (other
players, cards on their side, splits and the bankroll) and tried to break it. It found 13 problems and 4 small points.
Six were critical. Each fix below has a test that failed without it.

"Already there" means that version 1.0.6 showed the same fault.

## Critical

| # | What you would have seen | Already there | Fixed |
|---|---|---|---|
| 1 | Your J or Q was given to another player, so your hand was a card short | no | yes: a J and a Q read taller because of their tails, and are compared accordingly |
| 2 | Split hands reaching beyond your box were counted twice when nobody else sat at the table | yes | yes, after three rounds with nobody else at the table |
| 3 | With three or four hands a new card could join the hand next to the right one | yes | yes |
| 4 | The bet written down was not the one the panel had shown | no | yes |
| 5 | A bet that you typed was thrown away after undo, a popup or a new look at the table | no | yes |
| 6 | A sixth card was not counted when other players sat at the table | yes | yes |

## Important

| # | What you would have seen | Already there | Fixed |
|---|---|---|---|
| 7 | Restarting could count the same round twice | no | yes |
| 8 | A popup over the table forgot "I did: Surrender" | no | yes |
| 9 | The answer to "What did you bet?" could land on the next round | no | yes |
| 10 | Changing the rules rewrote the money of past rounds | no | yes |
| 11 | A double was missed when its card had the same rank as the card before | no | yes |
| 12 | Which split hand is played first was forgotten at every shuffle | no | yes, also over restarts |
| 13 | A dealer's card covered just as you split made the pair count twice | yes | yes |

## Small points

| What you would have seen | State |
|---|---|
| A balance below zero was forgotten on restart | fixed |
| Typing 0 as the bet recorded the smallest bet | fixed |
| Doubles with three or four hands are not seen on the practice table, which has no room to lay the card on its side | open: press **I did: Double** |
| A restart in the middle of a round forgets a bet that you typed | open: type it again |

## Found while fixing

* A table that takes the old cards away as it deals the new ones had the bet of the round before written down.
  Fixed.

## Not covered by the review

No real simulator and no real screen, only the practice table. The review did not measure how often 2, 3 and 5 are
confused, or judge the look of the panel.

Open critical bugs: 0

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

All of them were about one thing: a card that lies half under another, or has just moved, being counted twice or not at
all. Some faults had been made by the fix before, so the reviewer went back each time. Five rare ones stayed open up to
version 1.4.0. Version 1.5.0 has repaired them, but for a corner of the third. For its [third
look](#the-third-look-at-150) a reviewer played them as small games with both versions, thousands of them. This is how
often the fault came up:

| What goes wrong | 1.4.0 | 1.5.0 |
|---|---|---|
| What is left to see of a covered card is counted as well, in a hand of three or more cards that moves over while the card on top is not read for a fifth of a second | 37 of 192 | 0 of 392 |
| The same, when the card that lands on top is not read for more than a quarter of a second | 31 of 233 | 0 of 565 |
| A card that moves while it cannot be read, as an equal card is dealt, is counted twice | 60 of 288 | 18 of 288 |
| A covered card that is read as another value stays counted after its hand moves | 35 of 253 | 0 of 486 |
| Split hands that a table draws about a fifth smaller, with a J or a Q among them, are taken for another player's | 28 of 162 | 0 of 224 |

What is left of the third needs three things at once: your hand leaps more than half a card to the side, its last card
cannot be read for half a second, and an equal card flies to the same hand in just that moment. With smaller moves it
was 0 of 1,217. In no picture of a table has anybody seen it.

If the panel shows a card that is not there, click it and pick **Not a card**.

## Still not right, measured on the practice table

Measured with version 1.5, on real pictures of made-up games.

* **Without dealing animation, cards of other players that are half covered from the first moment can be missed.** If
  another player's hand of five cards lies there from one picture to the next, only a part of each number can be seen.
  In 960 rounds with one to three other players 91 of 10,488 cards were missed, 88 of them such ones at a copy of the
  trainer's table, and 9 were counted twice. In version 1.4 about every second round had a missed card. With a dealing
  animation every card is seen when it lands. If your simulator lets you choose, keep it on.
* **On a light table a word of its print can be taken for a card** while a message covers half of it: at one of 120 tables
  the S in "INSURANCE PAYS" became a 3 in every round. The panel asks about such a card. Answer **Not a card**.
* **With four hands of your own** the count is still wrong in about one game in seven: in 7 of 47 games of three rounds,
  by one to three cards. With one, two or three hands it was 2 of 193. All of these were games in which every pair was
  split, at a copy of the trainer's table. In version 1.4 about one such round in 16 with three or four hands had a card
  that was missing or in the wrong hand, even when the reading itself was perfect.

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

## Version 1.3.0: moves the cards do not show, table rules, early surrender

A reviewer that had written none of it went over this part three times. The first pass found one fault that ordinary play
would have met, seven smaller ones, and an old one; the second found one important fault and six small ones, most of
them in the repairs; the third found a few more in those of the second. All but one are fixed, each with a test that
failed without it. What you would have seen:

* **Shuffle** pressed while the finished round still lay on the table counted a surrender or double as a stand or hit.
* A double card that the screen missed and you typed in was never read as a double.
* "I stood" was forgotten when a window covered the table or the table was chosen again.
* The call **Shuffle** never showed in manual play unless you pressed **New round**.
* An early surrender against a dealer blackjack cost the whole bet instead of half.
* A dealer card that you typed in afterwards could look like a hit on a soft 17 and raise a false warning.
* New rules in the settings rewrote the log of rounds played before.
* A dealer's 10, ace and 6 counted as a blackjack if the 6 had been added last (also in 1.2.0).
* A round with a typed card, covered by a window and counted anew, was logged with the wrong cards.

**Left as it is, on purpose:** if you change "dealer hits soft 17" while he shows one, the round goes on. Whoever changes
that setting at that moment has most likely just seen him draw. **New round** ends it.

The reviewer compared the values and edges with early and late surrender with an exact solver on small shoes and found
no error in them. Random sequences of commands (over 100,000 games) ended in no crash.

### Windows over the table, and tables that are cleared in other ways

Most of these faults had one cause: after a window had covered the table, its cards were counted anew, and the app had to
work out which was which. Every repair left another gap. So it was built differently: a card now keeps one number for as
long as the table is watched, and the card reader says when a round goes on.

A fourth review went over nothing but that, with 4,100 games at tables that behave in all kinds of ways. It found two
critical faults, three important ones and four small ones. All but one small one are fixed, each with a test that failed
without it. Three of them were in version 1.2.0 as well, and the games showed more that were. This is what you could have
seen there:

* Your cards and the dealer's were cleared while those of other players lay there a little longer: the first card of the
  next deal was lost or counted twice, or the old round came back for a moment.
* A table that takes the cards away one by one: the last card of a hand, or the other players' cards, counted again.
* One of two split hands was bust and had been taken away, and the other one had the same ranks: its next card was not
  counted.
* A window over one of two split hands, or going from one to the other, made the cards of one count twice.
* A new card with the rank of an old one was taken for it, and the cards of the round counted twice. That happened 3
  times in 15,000 rounds without any window.
* **Yes, shuffled** was pressed after the round was over: the cards of that round were missing from the new count.
* A window covered the table before you had a card: the bet of the round became the one suggested for the next.

The reviewer has not seen the repairs since. They were tested like this:

| What was played | Result |
|---|---|
| The reviewer's 4,100 games again, where anything may cover the table while it is cleared | the count is wrong in 76; in 1.2.0 it was 448 |
| Of these, the 2,434 with all 13 ranks; the others use decks of 2, 3 or 6 ranks to provoke mix-ups | wrong in 23; in 1.2.0 it was 212 |
| 940 new random games, each played with and without windows: the panel, the log and the balance have to be the same after every step, also after corrections, undone steps and a shuffle | no difference |
| 3,480 new random games at tables that are cleared at once, hand by hand or card by card: every card has to count once, in its own round and hand | none wrong |
| 2,800 whole shoes without windows (15,000 rounds), many with hitches or few pictures a second | read as in 1.2.0, but for 4 shoes in which that counted cards twice. In 9 others a card or a round is still wrong, all of them at 4 or 7 pictures a second, or with hitches and no animation |
| 750 shoes without telling suits apart | read exactly as in 1.2.0 |
| 1,500 random games without any window, step by step against the version before | the same but for 18, in which a repair shows |

120 random games like these run with all tests.

**What can still go wrong** when something covers the table for more than a second:

* A pair that is split under it: its cards count twice, as a round of their own.
* If nothing but one card of another player lies there, it counts twice.
* If part of the cards are taken away under it, and the others come to light one after the other, those count twice. In
  all of the 23 games above the cards were cleared in parts while something lay over them.

**And without a window:** if a new deal brings the same ranks and the same suits to the same places as the last round, and
the table was not seen empty in between, the two are taken for one round. The small fault that is left is of this kind as
well. It has only been seen with a deck of two ranks.

## Version 1.4.0: test me, the review and the report

A reviewer that had written none of it tried to break the three new parts. It found two critical faults, five important
ones and seven small ones. All are fixed, each with a test that failed without it. What you would have seen:

**Critical**

* An answer in **Test me** given with **I did** or a hotkey was booked as the move as well. Whoever answered wrong and then
  played the better move had a wrong balance, and could be told "No more moves on this hand" in the middle of it.
* A hand that you did not answer was booked as if you had played the best move, which the app had never shown: a hit as a
  double, a stand as a surrender.

**Important**

* After **Yes, shuffled** the same hand was asked about again, and the first answer was lost.
* After **Split** the panel never said whether that had been right.
* At tables that deal both split cards at once it asked about the hand that is played second, and the other one could not
  be reached.
* Mistakes made while the log was off counted as luck in the report, without a word about it.
* In manual mode a right "Stand" on the panel was an answer only, so the dealer's next card went into your hand.

**Small points**

* A pair that could not be split any more was not asked about.
* **Take it out of the log** did nothing if the round had been put right while the window showed one of its hands.
* The practice said "you doubled" of a move that you had only named.
* "This session" in the review went by the clock, and took in the moves of a second copy of the app.
* A damaged session file with an impossible time, or with brackets nested without end, kept the report from opening.
* With a very long history the panel stood still for up to a second when the report was opened for the first time.
* A hand whose best move was in view already was asked about when **Test me** was switched on, and counted.

The reviewer found nothing wrong in these: 240 comparisons of hands with different best moves (nothing on the screen gives
the move away before the answer), 2,800 rounds against separate books (bet, result, edge, mistakes and their cost), 3,600
random clicks in all windows, 400 practice games, 15 kinds of damaged files, a killed app and two copies at once.

Repeating its tests with the repaired version showed one more, which is fixed, too: **Undo** after a wrong answer took the
last card away and left the answer.

### The second look

Then the same reviewer went over the repairs. The fourteen faults were gone, but it found nine others, some of them made
by the repairs. They are fixed in the same way, each with a test that failed before.

**Critical**

* A right answer stayed booked as your move when one of its cards turned out to be another one. So the app could ask about
  9 against a 6, be told that the 6 is a 10, and still count a double.

**Important**

* After a right answer, **I did** with another move was ignored. A hand that you had said you gave up could not be opened
  again.
* A click on the small move of a finished split hand sent the next typed card there.

**Small points**

* A hit and a stand that the log takes for one double counted as a move that was not logged, and the report gave no verdict.
* If something covered the table for a moment before you answered, the log did not get the answer.
* Another player's card that came while the app was still working out the best move made a wrong answer count as done.
* "Hit" or "Split" said, and then not done: the log and the report believed the word.
* When the left hand was split again after the right one had been played, a card on one hand changed the log of another.
* The second half of a double click on the pad counted as "this is what I did".

Three older faults of the same kind came to light on the way: a double on the right hand counted as a single bet after such
a second split (also in 1.3.0), insurance that was said twice was logged twice, and a double that nobody spoke of was read
differently on the first split hand.

I then found two more myself, both about an answer given just before the dealer shows a blackjack. "I give up" was booked
as half a bet although the whole one is lost, and after the repairs above "Hit" counted as a stand or a surrender. And a
wrong answer was missing in the review.

### The third look

The same reviewer went over these repairs as well. It found nothing serious: the nine faults were gone. It played about
8,500 rounds against its own books of the money, the log, the report and the count, with every kind of noise it could think
of. Six came out differently: one because of the third fault below, and five for reasons that are left as they are (see the
end of this section). About 2,000 steps taken back with **Undo** left everything as it had been before. It found three
small faults and an old one. All four are fixed, each with a test that failed without it:

* You said "Split", doubled the pair instead, and then pressed "I doubled": nothing happened.
* A right answer could be taken back although the game had gone on, if the next card had been typed in before it was seen.
* In manual mode a card that you typed in did not count against "I doubled" or "I gave up", so a hand could end as a double
  with four cards.
* If the table was chosen again in the middle of a split round, and both hands had the same card, cards could change hands
  (also in 1.3.0).

The repairs follow what the reviewer had tried out itself. It has not looked at them again. With them, 1,920 new rounds of
the same kind came out without a difference. Of split rounds like the last one, 22 of 120 had ended with a card in the
wrong hand; now it was none of 96.

These rare things are left as they are:

* In manual mode, whether an unsaid stand on a split hand was a mistake is judged by the number of hands at the end of the
  round.
* "Split" that was said and not done stays in the log if the hand ends with four or more cards.
* If **Test me** is switched off and on between an answer and the next card, a double that was not spoken of counts as a
  hit. **Last round** has the key that puts it right.
* A question "Same card?" that nobody answers keeps the first version of a covered round in the log.

## Version 1.5.0: finding the table, the check by totals, the small panel, and cards that move

Two reviewers that had written none of it tried to break it, one everything from the screen to the list of cards, the
other all the rest. They found one critical fault, 14 important ones and 15 small ones. What you would have seen:

**Critical**

* With other players at your trainer's table, about one of their cards in 900 was never counted, and the panel did not say
  so. Such a card lies still only for a moment before the hand makes room for the next one. (Also in 1.4.0.)

**Important**

* Another blackjack game at the place of your table was counted, and your own round once more when you came back. (Also in
  1.4.0.)
* Without dealing animation, or when the cards fly fast, a new card of yours could stay uncounted, or a new round began in
  the middle of yours. (Also in 1.4.0.)
* A screen that you plug in while the app runs was never searched for the table.
* If a chat lay over an edge of the part that you chose, its text was kept in the picture of the table.
* A card that you added with **+** was called "counted twice", and the first key took the right card out.
* Most missed hit cards were not noticed, although the table printed the total that shows them.
* Version 1.4.0 refused the settings of 1.5.0.
* The small panel hid every message while there was a question or the keys of **Test me**.
* A total that did not fit was not mentioned while another question waited.
* On a Mac with a sharp screen the app moved its panel onto the cards. (Seen in a simulation.)
* **Leave it** could not be undone. **Undo** took out a right card instead.
* If the desktop could not be written to, the report of a problem was lost, with your words in it.
* A right card that one total had confirmed was changed by the next total, if another card had been missed.
* A user name with letters such as Ł or é could stay in the problem file.

**Small points**

* Two of the checks that are shown as evidence passed even if every card was given to the wrong person.
* A search for the table took up to 2 GB of memory on a large screen.
* With a narrow box for the dealer, one of his cards was counted twice.
* A card that kept reading as something else made the app slower and slower.
* A table that was chosen while it was empty, and then moved to another screen, was not looked for.
* A half covered card that is already there when you choose the table is not counted, and nothing said so.
* The voice said one more word after you had switched it off.
* The small panel said "click it above" where there is nothing to click.
* The place that you had given the panel was forgotten once the table had lain under it.
* **Leave it** was asked again after the table had been found again.
* The place of the problem file was cut off in the message.
* After **Undo** of a correction, the message about it stayed.
* The README left out some of what is in the problem file.
* Two that only the maker meets: a prepared problem file could stop the tool that opens it, and the test that the app
  never clicks or types was easily got round.

All are repaired, each with a test that failed without it, but for two: a chat over the table and half covered cards.
The app cannot tell these from the table, so the README and the chooser tell you about them.

### The second look

Then both went over the repairs. At normal speed the part that follows the cards got 6,755 cards at the copy of your
trainer's table and 7,848 at made-up ones, without pictures, and not one was wrong. In 445 rounds at tables that print
totals no right card was changed or asked about, and all 58 cards that a total had changed were right then. They found
four more important faults and seven small ones.

**Important**

* If the felt had another colour than the day before, or you chose another one, the app believed that something lay over
  the table. It did not notice the ends of rounds, and the cards of two rounds stood in one hand.
* Another game at the place of your table was still counted in about one of six pairs of made-up tables.
* A hit card that was misread for a moment after it had landed could be counted twice. One of the repairs had made this.
* The check by totals fell silent just when many cards were missed.

**Small points**

* If you chose the table while its start page was still there, it was out of sight for some seconds when that page went.
  One of the repairs had made this, too.
* At tables that print the total 2 seconds after the card, the panel asked about right hands.
* A card that you had typed too high was never in question itself.
* In the small panel the longest line lost its last words.

These are repaired in the same way. Four are left as they are:

* At tables that are much faster than your trainer's, or that stutter, a card can still be missed or counted twice. The
  README says how often.
* A card that you typed too low is not in question itself. The panel asks for a missed card first, because that happens
  far more often.
* If a ten in a soft hand is misread without a doubt, the total does not put it right, and the panel offers to take that
  card out. Look at the table before you answer.
* "The card you added?" stays until you answer it, even if the total has answered it meanwhile.

### The third look at 1.5.0

Then both went over those repairs, and played the old faults again. **Neither found a critical fault.**

One read 2,465 pictures twice, with the app's fast way of reading and with one that remembers nothing of the picture
before: not one of 6,690 cards was read differently. It played 10,000 cards from shoes that were stacked so that pairs
come up again and again. The other let a restless user open the settings, the report and the small panel, pause, and
report problems, while seven whole games with 676 cards went on. All were counted rightly.

**Important**

* A window of the app that lay over the cards of another player hid them from the count, and the panel said nothing.
  (Also in 1.4.0.)
* Settings that another program held while the app started were taken for damaged and thrown away. (Also in 1.4.0. Only
  seen with a made-up lock.)
* If you split a second time and the new hand came to lie where a bust one had been, the next card went to the bust
  hand. (Also in 1.4.0.)
* A computer that manages only every third or fourth picture misses single cards of other players. (Also in 1.4.0.)
* A card of another player can be missed if it has the rank of the card before it and lands just as the hand is laid
  closer together. (Also in 1.4.0. Seen once, with a stacked shoe.)
* Another game on the same felt is counted if it has no cards yet when it appears between two of your rounds. (As the
  README says.)

**Small points**

* After a split, a right hand was asked about, if a total had just brought in one card of the pair.
* A missed card that makes a pair was asked about after 3 seconds, every other one after 1.4.
* The warning about another table lost its last word.
* A balance that was damaged on the disk went back to the bankroll of the settings, and the panel did not say so.
* Retrained cards that another program held were called damaged.
* A lock file without anything in it stopped the app from starting, and so did a log file that another program held.

The small points and the first three important ones are repaired, each with a test that failed without it. For slow
computers two causes are repaired, and the README says what is left. The last two are left as they are. The reviewers
have not looked at these repairs again.

## Not covered by the review

No real simulator and no real screen, only the practice table. The review did not measure how often 2, 3 and 5 are
confused, or judge the look of the panel.

Open critical bugs: 0

# Decisions

Choices made without asking, why, and what would change them. Newest section last.

## What the app is for

* **Your own play-money simulator only.** The panel says so and the README repeats it. The app has no code
  that can click, type or bet, and a test fails if anyone adds some.
* **"60 turns"** is read as 60 full working turns in the project thread, not 60 single commands.

## Rules you did not specify

| Question | Default | Why | Change it in |
|---|---|---|---|
| Can a split hand be split again? | **No** (2 hands at most) | You asked never to be advised something the table does not offer. With "no" the advice is always legal; if your simulator does allow it, "no" costs about 0.04% | Settings, "Hands after splitting" |
| Split aces | One card each, no resplit | Usual rule, and the one in both cited sources | Settings |
| Doubling | Any first two cards | Same | Settings |
| Dealer checks for blackjack under an ace/ten | Yes | Same | Settings |
| Bankroll and limits | 10,000, bets 10 to 500 in steps of 5 | Round numbers for play money | Settings |
| Kelly | Half Kelly, at most 2% of the bankroll | Full Kelly swings hard and assumes the edge is known exactly | Settings |

**One click for blackjacktrainer.fyi.** Its sign says "6D · H17 · DAS · Late surrender · 3:2 · Peek" and bets of 10
to 1,000, and that is what "Set up for blackjacktrainer.fyi" fills in. Two things the sign does not say are assumed: a
shuffle after about three quarters of the shoe (only used to decide when to ask "was it shuffled?") and up to four hands
after splitting. The defaults stay as you wrote them, so another simulator is not given these rules by accident; on a
computer without settings the app asks once which it is to be.

**Cards that do not fit the settings.** Only what a card can prove is taken up, over every round of the session. A
dealer who draws on a soft 17 shows it by the card. One who stops on it only shows that no card came, which a missed
card does too, so it is said the second time, and a round in which he drew on one weighs twice as much. Nothing is
changed by itself.

**Leaving a cold shoe.** Where nobody else gets cards, sitting out changes nothing, so the advice is to start a new shoe.
"Alone" means no card of anybody else in this round or the three before. The count to leave at is -1: in a simulation
with blackjacktrainer's rules (10,000 players, 10,000 rounds, half Kelly, shuffles taken to be free, reshuffle at three
quarters) leaving below -1 won 42.5 per 100 rounds against 20.4 with the smallest bet and playing on, at 3.4 extra
shuffles per 100 rounds. Below 0 it won 53.9, at 11.9 extra shuffles. It is a setting.

**Why a move is not basic strategy's.** The line names the count when it is at least 1 either way, and otherwise the
cards, because near zero the difference comes from which cards are left, not from how many high or low ones.

## Which house edge is "cited"

* Wizard of Odds, [appendix 9, 8 decks S17](https://wizardofodds.com/games/blackjack/appendix/9/8ds17r4/): overall
  return **-0.5721%** without double after split, resplitting to four hands except aces. This is your rule set
  word for word plus the resplit rule, so check 3 simulates exactly these rules (`max_split_hands=4`).
* Las Vegas Advisor, [The House Edge at Blackjack](https://www.lasvegasadvisor.com/gambling-with-an-edge/the-house-edge-at-blackjack/):
  -0.57% for the same rules and another -0.04% for "no resplits", so **-0.61%** for the app's default. That is
  simulated and reported too.
* The published value for *splitting tens against a ten* (-0.419974) is not used as a reference. It depends on
  how often tens are split again; forcing resplits to four hands gives -0.364 ± 0.002 in our Monte Carlo and
  an optimal player would not split tens at all. It has no effect on the house edge.

## Expected values

* **Exact composition**, not true-count tables, drives the live advice: the app knows every card seen, so it can
  do better than a human counter. The Hi-Lo count is shown because you asked for it and because the
  10M-round simulation uses it.
* **Peek information counts.** If the dealer shows an ace and has checked, the hole card is not a ten. The
  next-card odds take that into account, so they can differ slightly from "cards left / total left".
* **The Monte Carlo checker was written first**, before any engine code, by a different author than the engine,
  and was itself checked against 20 published values (19 inside their 95% interval, as expected).
* **"Within the 95% interval"** cannot hold for every one of many hands: a perfect engine still misses 1 in 20.
  All hands are fixed in advance and printed, and the check also tests that the miss rate is about 5% and that
  no hand is outside the simultaneous interval.
* **The simulated house edge is about 0.03 points worse than the published one.** The published number is for a
  fresh shoe. With a cut card, rounds with many small cards use up more cards, so a shoe has slightly more bad
  rounds than good ones. The simulation deals whole shoes and shows that; the gap is well inside the 0.1 allowed.
* **Few cards left.** The engine refuses to answer when the shoe could run out in the middle of the hand, and the
  panel says so, instead of showing numbers that would not be exact. It sets aside 30 points for a split hand that goes
  over, 21 for the last one and 16 for the dealer.
* **Early surrender.** It is chosen before the dealer looks for blackjack, so while it is on offer the figures for the
  other moves are for before the look too, each with the chance of losing to a blackjack in it. Simulated with 6 decks
  and a dealer who stands on soft 17, over 20 million rounds each: -0.60% without surrender, -0.53% with late and
  +0.03% with early surrender. At the same time a mistake was mended: late surrender at a table without a peek was
  priced at half a bet, although a dealer blackjack takes all of it there.
* **The bet limit has the last word.** If even the table minimum is more than the largest share of the bankroll that you
  allow, the advice is to sit out.

## Cards and corrections

* Tens and faces are one value for the maths ("10" on the pad) but 13 separate symbols for recognition.
* An unsure card counts at once with the best guess and is marked, so the count is never silently behind. Your
  answer then corrects it.
* **Moves that the cards do not show.** A surrender looks like a stand, and a double whose card lies upright like a
  hit. Where both are possible, what you say counts (**I did** on the pad). Without that the cards may prove it: a
  dealer who stops below 17 had nobody left to play against, unless a card of his was missed, so this is not assumed
  where Stand was advised. A table that has laid a double card on its side would do so again. Failing all that, the app
  takes the move it advised, as it does for insurance: you follow it as a rule, and taking the other one would leave
  the balance and the log wrong more often. A surrender or double taken this way is named above the last result, and
  **Last round** has a key for the other reading, which rewrites the balance and the log. Advice that the panel has not
  shown, in test me, cannot have been followed. Then the plain move counts, a hit or a stand.
* **Cards beat words.** If you say that you stood, doubled or gave up, and the screen then finds one more card on that
  hand, the move you named was not made. The hand goes on, and the log has what the cards show. It is the same the other
  way round: no hit or double without a card, if the dealer has played, and no split with fewer than four cards in the
  end. With four or more the word stays, because then the split itself may have gone unseen. A card that you type in may
  be one that was missed before you stood, so after "I stood" it joins the hand and the word stays. After a double or a
  surrender no card can have been missed, so there it beats the word like one on the screen.
* **A blackjack that the dealer finds by looking leaves no time for a move.** What you had said a moment before is then
  what you decided, not what you did: no other move is read into the missing card. The round costs one bet, also after "I
  give up" where the surrender is late. The log and the review keep your word, and so they do with any answer in test
  me. An early surrender comes before he looks, so it is in time and costs half a bet. Where the dealer does not look,
  there was time for every move, and the cards and words count as usual.
* **What you say last about the same cards counts.** That puts a wrong key right, also when the hand was over by it: after
  "I gave up" comes "I stood". The exception is a double whose card lies on its side, because that is no matter of words.
* **A card keeps one number for as long as the table is watched.** If a window covers the table for more than a moment,
  the screen reports the round as over, for it cannot know better. When the cards turn up again in their places, it says
  that the round goes on, and they have the numbers that they had before. Cards that it has counted a second time by then,
  because the table came to light bit by bit, are named together with their first number and taken back. So what you said
  about a card or a move, your bet and the log stay where they were, and nothing has to be worked out from ranks and
  times. Up to version 1.2.0 such cards got new numbers and were compared with the old ones. Three reviews in a row found
  another case in which that went wrong, so it was replaced.
* **A round that the table shows again is read once.** If you choose the table again and a round ends with the cards that
  it had before, its decisions and what you said about them are taken from the first time, so the log and the balance do
  not change by themselves.
* **New rules begin with the round on the table.** The rounds before it were played by the old ones, and are read,
  logged and paid as before.
* **A decision is priced with what you could know.** If other players draw after you, their cards do not count
  for the decision you made before.
* **Whose word counts.** You know better than the recogniser: once you have named a card, a second reading does not
  change it. Only when a card turns out not to lie there at all does it go, whatever it was called.
* **Undo** takes back the last thing that happened, seen or typed, and reaches back through three shoes. "Yes, shuffled"
  and what it did to the round are one step.
* **The new shoe begins with the round that gave it away.** When more cards turn up than the shoe can still hold, the app
  asks whether it was shuffled. A yes puts the round in which that happened into the new shoe, also if the answer comes
  after it, so its cards stay counted.
* **Questions and answers outlast a window over the table.** "Is it still the same round?" comes back with the cards, and
  the answer counts as if nothing had covered them. A card that you name meanwhile is compared with those that you typed
  once the round goes on. Decisions of a round that turns out to be none do not stay in the log.
* **Looking at the table again in the same round.** Each card on the table is compared with the ones known: the same
  value in the same place first, then what was corrected, then the same value elsewhere. From how many fit, and from
  what the user did before (pressed **New round**, or just opened the selector), the app works out how likely it is that
  this is still the same round. Above 90% it does not ask. Otherwise the panel asks, and the likelier answer counts
  meanwhile. In 4,000 random cases of each kind, the same round was always recognised, and another round was taken for
  the old one without a question in 3.1%, or in 0.6% if the user had pressed **New round** before (after typed cards
  5.7% and 0.7%). `python -m blackjack_coach.verify.look_again` measures this; its output is in `evidence/look-again.txt`. A higher bar than 90% would mean more questions. The first version began a new round at the slightest difference, and then every card counted twice.

* **A missed card is added where it belongs.** Every row of the panel has a **+**. The picker stays open, since a
  blind spell is several cards, and the number keys go to the same place while it is open. The place is chosen
  by you, not by the order of the deal: after the screen has missed something, the order is unknown.
* **A card added by hand and then seen counts once** in a hand of yours or of the dealer. Same value, same place
  (after a split: the same hand), same round: it is taken to be the same card and the panel asks "The card you
  added?". An unanswered question means "the same". Two equal cards in one place of which you typed one and the
  screen found only the other are far rarer than the screen finding the one you typed. A relabelled or corrected
  reading is matched again, and correcting or removing the one card that is shown deals with both.
* **Among the other players it is the other way round:** both count until you say that they are one card. Several
  hands lie there, so an equal card is quite likely another player's, and dropping it would leave the count short.
* **A round that is over can be put right,** because a table can change hands before a wrong card is noticed.
  The finished rounds of the shoe can be opened; their cards can be added, changed and removed. The count, the
  balance and the next bet follow. The decision log is written when a round ends. It is rewritten only when the
  decisions themselves turn out otherwise, as when you say that a double was none. Decisions that wait for a "same
  card?" answer are held back.
* **A round that ends while you are adding keeps your cards.** The picker moves to that round with you instead
  of putting the next card into the new one. A new shoe closes the picker: what was being added is not in it.
* **A window over the table does not double your cards.** If the screen reported a round over and then finds its
  cards again, the round goes on in its old place, with all that you had typed into it, each card in the hand it was in.
  What you typed while the table was covered is compared with the cards of the round: it may be one of them, if none of
  them has been taken for it before. A round that you end with **New round** stays ended.
* **Split hands stay split** when you add a card. For a first split the pair is read from the first two cards that
  the screen counted, or from a card you typed, since nothing says when a typed card was dealt.
* **Choosing the table again** after adding cards: a typed card that is not to be seen there is no proof of a new
  round if the screen finds others of the old one. The panel asks whether it is the same round. A card of another
  value that now shows in the same place is not taken for it, mistyped: it has just been dealt.
* **A round that you empty by hand keeps its number,** so the older ones are not renumbered under your finger.
* **Bets and late cards.** A bet that you named for the next round stays for the next round when you fill in an
  older one. If you take your cards out of a finished round and put the right ones in, its bet stays.
* **"Off table"** is for a card that was seen but belongs to nobody any more. It counts against the shoe only.
* **In manual mode a round starts by itself** with the first card after the dealer can take no more. **Player** or
  **Dealer** chosen on the pad after that is for one forgotten card of the finished round; a choice that stayed would
  put the whole next round into the old one. **Other** stays chosen, as everywhere: at many seats the other players
  are dealt first, so their cards of the next round follow. If you sat the round out, only a dealer's card goes back
  to it, because in the next round it would pass for the up card.

## Your money

* **The bet written down is the one on the panel at the deal**, not the one suggested after other players' cards
  have come. A table that takes the old cards away as it deals the new ones is never seen empty, so the bet is also
  taken at the moment the app sees that the old round is over. If something covers the table before your first card, the
  bet of that moment still holds when the round goes on. The balance knows the round on the table by its cards, not by
  its number, which changes when you say that the shoe was shuffled.
* **The balance is worked out from the cards**, so it is only as right as they are. A round whose result the cards
  do not show is left out and marked unclear, never guessed.
* **A bet that you typed stays with its round**, also when a card of it is taken back and entered again, or the
  table is looked at afresh. A typed 0 stays 0.
* **Split hands may leave your box.** At a table that draws other players' cards smaller, size tells them apart.
  Otherwise a card beyond the box is yours only if nobody else has had a card for three rounds, you hold two cards
  already, and it lies in their row.
* **So may a long hand of the dealer.** A card beyond that box is the dealer's if it lies in one row with that hand and
  nobody else's card is nearer. It was counted as another player's before, and again as soon as the hand closed up.
* **A J or a Q reads taller than other ranks** because of its tail, so its size is compared accordingly. Without
  this, a hand with a J or Q could be given to another player.
* **Which split hand is played first** is learned from the table and kept over shuffles and restarts.

## Reading the screen

* **A card counts after three equal pictures** (0.2 seconds at 15 pictures per second), never while it still
  moves. That is what keeps sliding and turning cards from being counted twice. If it already read clearly while it
  slid to its place, two pictures at rest will do, but only if they are at least 0.15 seconds apart, which is on a
  computer that takes fewer than 7 a second. There the third picture often never came, because the round was cleared
  first. Two pictures that follow closely look the same when the simulator only stutters. A card that lies for less
  than two pictures is still missed.
* **A card that stops on its way is one card.** If a card had only just come to its place when it left it, by itself,
  and the same rank turns up further on, the first count is taken back and the card is counted where it lands.
  Without this, a simulator that stutters, or draws its animation only ten times a second, made the app count many
  cards twice. `python -m blackjack_coach.verify.moving_cards` checks this.
* **A card that stops on its way off the table is not a new one.** A simulator that stutters while it clears the table
  shows the old cards at some other place for a moment, and up to seven of them were counted again. Now the app waits if
  a hand is lost from sight as a whole and one of its ranks turns up elsewhere within 0.3 seconds. What still lies there
  a second later was dealt. Nothing waits if the suit is surely another one, if the card lies on a hand that has stayed,
  or as soon as one comes that cannot be an old card. Cards that lie face up elsewhere for longer than a second, such
  as on a discard pile, can still be counted again. A message such as "You win!" may cover some of them until they
  leave. They count as just lost from sight then, not as lost long ago. The same goes for cards of which too little shows
  to read them, as long as that little is still there. And equal cards that pass each other on the way are told apart
  again as soon as their suits can be seen.
* **Where a card comes from tells whether it is new.** A card is followed from one picture to the next while it flies.
  No card of a hand leaves its row and comes back to it, so one that comes from elsewhere is a new one. Before, a 2 that
  flew into a hand was sometimes taken for the 2 that lay covered there, and it was never counted.
* **A hand closes up, it never spreads.** It makes room for the next card by moving to the left, and its cards come
  closer together in the same row. So the last card is followed while it slides, and the covered ones go with it. What
  turns up farther out, or above the row, is none of them. The one exception is a pair that is split.
* **A card that is pushed aside at once counts, too.** At your trainer's table another player gets a card every 0.45
  seconds, and the hand makes room for the next one. At 7 pictures a second the card then lay at each place for one
  picture only, and the wait for three equal ones began anew each time, until the next card covered it. Now what was
  seen before such a step counts as well.
* **A hit card that is misread for a moment is one card.** Just after it has landed it may read as something else, and
  the hand moves on below it. Both looked like a second card there. In 289 made-up games with 32,000 cards, most of them
  too fast, stuttering or watched too slowly, 207 cards were missed and 201 counted twice before this rule and the last
  one, and 175 and 57 after them. At normal speed there was no mistake before or after.
* **Two cards read for certain are two cards.** A fan with no room left closes up so far that the next card lies exactly
  where the last one lay. It was taken for a misreading of that one. But no card changes its rank, so if both were read
  beyond doubt, the second one is new.
* **A hand of seven is known by its last card alone.** At your trainer's table a hand lies closer together with every
  card, and from the seventh on only the last number can be read. Each new one comes to lie exactly on the last. Without
  animation, or on a slow computer, nothing that was known of the hand could be seen any more from one picture to the
  next. That looked like a new round, and everything on the table was counted again. Now the app remembers which cards
  had to give way, and what lies at the end of a hand, or further right, belongs to that hand.
* **Nobody deals a card between two others.** At your trainer's table the first two cards of another player lie side by
  side. When the third one comes, the second is pushed close to the first, much farther than a card moves otherwise, and
  the third one lands where the second lay. On a slow computer all of that happens from one picture to the next, and the
  second card was counted twice. Now what turns up close beside the first is the second one, whatever lies at its old
  place.
* **What something lies on is still there, what had gone before is not.** A card that flies over an equal one hides it
  for a picture or two, and what shows there again is the one that lay there. But when the cards leave the table one
  behind the other, they also fly over places from which others have gone. Those are not under anything.
* **What is still wrong now and then.** These faults are known. They are rare, and what we tried against them did more
  harm elsewhere, or would have.
  * If one of my hands is split again while the first card of another one is covered, and that hand has a double on its
    side with the same rank as its neighbour, the double can be counted twice: about one in 50,000 rounds of a
    simulation with up to four hands.
  * If a hit card covers the rank beside it, is misread as it lands, and the next card comes within about half a second,
    one card too many can be counted.
  * A card of another player that lands under the mouse pointer and is taken for mine stays in my row for that round. It
    is counted once.
  * If I have only jacks and queens, and so has the dealer, in the first round of a session with other players, their
    smaller cards are shown as mine for some seconds, about once in 250 starts. The count is right. Those two ranks
    print a tail, so their size says less.
  * With some fonts the 5 is so thin and so near to the round corner of its card that it is not read: one in about 5,000
    cards at made-up tables, none at the copy of your trainer's.
* **Small suits are compared one pixel aside, too.** Whether two equal ranks are the same card is told by the suit. A
  small one is only five or six pixels wide, and if its card lies half a pixel further on, its print falls on them in
  another way. Of 12,414 pairs of the same suit 19 were taken for two suits, which can make a card count twice. Now none
  is, and hearts and diamonds of that size are still told apart in most cases.
* **A split is not mistaken for a hand that moved.** On a slow computer the two cards of a pair can be seen apart
  only once or twice before the next card lands beside one of them. If that card has their rank, it looks as if both
  old cards had moved the same way. A card of their rank that lies far off, and lay there a picture ago, says
  otherwise. The count was right even before, but the app took the two hands for one, so its advice for them was wrong.
* **Two looks at every picture.** The first finds cards without knowing the table. As soon as a few cards are read
  beyond doubt, the app knows how the cards of this table are printed, and a second look finds what the first one
  overlooked. Below every letter the white of a card begins again, like another card lying there, and the large letter
  in the middle of a king or jack was counted as an extra 10. So the second look takes a corner only if something shows
  around it: the table, or a line or shadow on the card below. A window over the table has straight edges like a card,
  so the second look leaves out what starts a word. The size of a card is taken only from cards that can be seen as a
  whole, and not from one that looks far larger than the rest: the white of a card can go on into the white of a window
  that lies on it. Once that was taken for the size, the cards under a text window were no longer known to be covered,
  and were counted again.
* **Only the paper that has changed is searched.** While a card flies to its place, all the others lie still, and to
  find their ranks takes much longer than to see that nothing has happened to them. So each picture is taken apart into
  its pieces of paper, and only those that look different now are searched. What was found on the others is known. At
  the copy of your trainer's table, a picture in which something moves took about 140 milliseconds on our computer, so
  there were 7 of them a second at most. Now it takes about 45, and the app keeps up with the 15 that it takes. On 8,419
  pictures of 36 games, with 48,489 cards, nothing was read differently. A felt as pale as paper is one single piece, so
  nothing is gained there.
* **On a slow computer the cards come first.** If reading a picture takes longer than it takes for the next one to come,
  pictures are left out, and the newest one is read. Another player's card lies still for only a third of a second before
  the hand makes room for the next one, so there may be no more than two pictures of it. While pictures are left out and
  cards are moving, everything else waits, for two seconds at the most: words on the table, printed totals, and learning
  what the table looks like. And a card counts if it lay at the same place in two pictures a quarter of a second apart,
  instead of in three. At the copy of your trainer's table with three other players, with only every fourth picture read,
  11 of 5,212 cards were missed then, and none was counted twice.
* **A piece of table walled in by print is not a card.** A banner lay on a printed line, the taller letters beside it
  reached up into the banner, and together they framed a stretch of the table like the corner of a card: the "s" of
  "stand" was read as a 5, without a question, and again in later rounds. A card has a straight left edge that goes on
  below its number. So what goes on for 16 times the height of its number and shows no such edge and no suit is not
  taken for a card.
* **What a banner leaves of a card is no new card.** The foot of a crown and half a diamond below a banner were read as
  a 7. If that place looks as it did when the card could still be read, and nothing was read there then, it is left out.
* **A 10 that lies partly under the next card is made whole.** In the hands of other players the next card can hide a
  part of the 0, and what is left looks like no rank. At the copy of your trainer's table it hides a quarter of the 10.
  Of 76 such tens none could be read at first sight. But a 0 is the same on both sides of its middle, so as long as that
  can be seen, the app knows what the hidden part looks like, and adds it. Then it read 35 of 35. It does so only where
  what can be seen looks like no rank, because half a K that is made whole in this way looks like a 10, too.
* **Two equal cards in a row are two cards.** Some cards show their rank in both upper corners, and the second one must
  not count as another card. Of two 9s in a tight hand the second one was left out for that reason, although all of it
  could be seen. Its own white tells the two apart: that of a card that lies on another one goes on beyond its end.
* **The white of a card has an end.** A table can be so pale that it passes for paper, and there a black disc with the
  total 20 was read as a doubtful Q. The white of a real card ended somewhere in all of 27,946 readings at 300 tables.
  So a doubtful rank on white that has no end is left out.
* **Large windows** (screens with a high resolution) are read in a smaller copy, but only as small as the cards on
  it allow.
* **The app knows what the table looks like.** It remembers up to 300 fine details in each of 24 parts of the table,
  such as edges of print, the colours, and the cards that lie there. If a picture does not show enough of that, it does
  not show the table, and nothing is concluded from it. The app then looks for the table in a picture three times as
  wide and high. If it finds it, it follows it. If not, it says that the table is out of sight and waits. The first
  version read whatever was at the chosen place, so a minimised simulator ended the round, and another window dragged
  across the table made its cards count twice. On a table with hardly any print, the colours and the cards have to do.
  Such a table is not always found again.
* **The table is found anywhere, and at any zoom.** Until version 1.5 a table that had moved farther, or had another
  size, had to be chosen again, and so it was every day if the browser opened somewhere else. Now all screens are
  searched for it. The comparison pixel by pixel stays the first choice, because it is exact and takes a few
  milliseconds. It works only near the old place and at the same size. Patches that can be told at any size (SIFT, which
  is part of OpenCV) find the rest in one to two seconds. A trained network was not needed: of 78 practice tables, 76 to
  78 were found at each zoom from 60% to 150%. In 1,320 pictures of other tables nothing was taken for the known one but
  tables of the same make. Where print is missing there is nothing to compare, and the user has to choose the table.
* **Every part of the screen has its share in that search.** At first the 6,000 clearest patches of a whole screen were
  compared. Beside a window full of text nearly all of those were letters, and a table was found in only 20 of 36 tries.
  Now they are the 60 clearest of each square of 128 pixels, and it was found in all 36. The screen is gone through in
  tiles, because all of a 4K screen at once took 2 GB of memory. It takes 0.1 GB now. Tiles that still show the same are
  not gone through again, so that a search every 10 seconds costs little while somebody reads a page.
* **A message across the table does not hide it.** When the browser is zoomed at the end of a round, a banner such as
  "DEALER WINS" lies over the printed words, and other cards and totals lie where the last ones were. So less than half
  of what was known could be seen, and the table was overlooked. Now it is enough if patches from all over the table
  fit, at least three in each of four parts. Nothing else came close to that in 1,200 pictures of other tables.
* **The table cannot be turned.** Hands grow out of step with the table when it is zoomed, because the gaps between
  their cards are rounded. A table turned by one degree then fitted more of the cards, and was ruled out as impossible.
  Now only the size and the place are looked for.
* **A new zoom is not new print.** On a table with few words, all of them are somewhere else after a zoom, while the
  felt has the same colour. That was taken for the same table with other words on it, and the cards were read at the old
  place. Now the app first searches all screens, and only if the table is nowhere else it believes that the words have
  changed.
* **It starts with yesterday's table.** One picture of the table without cards is kept in the data folder. With it, the
  app knows on the next day what to look for, and reads nothing until it is there. Before, print on the desktop at that
  place could be taken for cards. The picture is written at most once a minute, and deleted when another table is
  chosen. The screens are photographed only while the table is out of sight, and those pictures are never saved or sent.
  What lies over an edge of the chosen part from the beginning, and never moves, cannot be told from the table itself. A
  chat there would be in the picture as well. To leave out all that does not look like felt would cost many tables the
  print by which they are found. So the README and the chooser say that no other window should lie over the table.
* **Screens are looked up again before they are searched.** What takes the pictures remembers the screens as they were
  when it was made. A table that was moved to a screen plugged in since then was not found.
* **A table that was just chosen is looked for, too.** Until cards had been seen on it, the app took whatever was at its
  place for the table, without a word, because the first page of a game may look different. Now it says that the table
  is out of sight and looks for it, and still takes what lies there for it as soon as a round is dealt on it.
* **A card that was cleared away is gone.** After a zoom the app compares the cards on the table with those it has
  counted. One that it did not see there could be hidden, so the next card of its rank was taken for it. But a hand of
  another player who has gone bust is often cleared at once, and then a new card was not counted. Now the app remembers
  which hands it has seen go. And a card that could not be found again after the table had changed its size or place
  comes back only in the hand where it lay, unless the others turned up in other hands as well. Otherwise the dealer's
  hole card was taken for a card of a hand that had been cleared meanwhile.
* **A whole round makes the table known.** The app is only sure of a table once it has seen cards of the dealer's and
  of yours on it. With a box that does not fit, yours count as other players', and a minimised simulator went
  unnoticed. Now three cards at once, wherever they lie, are enough too.
* **A little print must fit to the letter.** A window that stopped a short step further on was not found if a new card
  lay on one of the few parts with print, and the app watched beside the window. Now the table is found if nearly
  every detail of the print that shows fits there, and none at the old place.
* **Something on top of the table hides cards, it does not remove them.** A card under another window stays in the
  round, and a table that is cleared meanwhile is not yet the end of it. The app's own windows are known for certain,
  so a card under one of them counts as hidden even where the app does not know the table, such as where the cards of
  the round lay when the watching began. Anything else has to be larger than a card: the dealer's face-down card of
  the next round lies where one of his cards was, and taken for a cover it made the app miss the new cards. What the
  app cannot know is what is dealt under there. So a message that appears where the cards were delays the end of the
  round until the first card of the next one, 2 to 3 seconds later. The count and the bet stay right.
* **A darkened table keeps its cards.** Some simulators darken the table for a message. If it got so dark that no
  card could be read, the round was taken to be over, and the whole hand was counted again when the light came back.
  While it is dark and no card of mine or of the dealer can be read, the cards now count as hidden. A round that ends
  meanwhile is noticed when the light is back.
* **A few cards seen beside a window are not a new table.** While the table is out of sight, some of its cards may
  still be read beside whatever hides it. If they are known cards where they were, but not all of them, it is the
  same table. Before, they were taken for another table with those cards on it, and counted again.
* **Another table is not mine until you say so.** A table that looks different, at the place of mine and with cards on
  both sides, was taken for mine in a new design. But it may just as well be another game in another tab of the browser.
  Then the cards of another shoe were counted, and my own round once more when I was back, without a word. Now nothing
  is counted there, and the panel says so and what to do. There is one exception: if the table of the other day has not
  been seen since the app was started, nothing has been counted yet, and what lies at its place with cards on it is
  taken for it.
* **Some print of another table always fits.** Other blackjack games have words and lines, too, and among thousands of
  details some lie at the same places. Of 986 pairs of made-up tables about 130 were taken for one another, often as the
  same table in the dark. Now a detail counts only where the colour around it is right as well, and if a message darkens
  the table, all its colours have to be darker by one and the same factor. Six of the 986 pairs are left.
* **Another game on the very same felt is told by its cards.** A second page of the same site can have the same felt,
  the same buttons and the same chips. But another whole round of cards cannot lie there a moment after mine. So if half
  of the print goes from one picture to the next, at least two of my cards, and at least half of them, have to be there.
  The search of the whole screen also looks for what is missing: my own table never lacked more than 15.4% of its print
  in 286 games, and 88% of the others lacked more than 16%. What is not noticed is another game on the same felt that
  has no cards yet when you open it, or that you open between two rounds.
* **Another felt is not something that lies on the table.** If the table had another colour than yesterday, or a player
  chose another felt, all of it seemed to be covered, and the end of a round was not noticed. Now its look is learned
  anew if the outlines of its print are still where they were, or if cards lie on it and it ends where it always has. A
  table that stays dark for longer than any message is learned as it is.
* **The first page of a game may darken the table.** If you chose the table while a start page lay over it, hardly any
  of the learned picture was left when that page went away. The table counted as out of sight for 3 to 9 seconds, and
  the first round could be missed. What has nothing to do with the page gets brighter by one and the same factor then.
  If that is so for a fifth of the print, it is the same table. Of another table, or a page of text, it was a tenth at
  most.
* **Nothing is learned through a window.** What a card has hidden since the watching began is learned only when the
  bare table around it looks as it was learned. Otherwise a window that lay over it at that moment became a part of
  the table, and later windows like it were not seen to lie there.
* **A window that lay there from the start is forgotten when its edge is gone.** When the watching begins, the app takes
  for the table what it sees beside the cards. If another window lies over a part of it at that moment, that window was
  taken for a part of the table, and when it went away, the table itself looked like something on top: the cards there
  counted as hidden. Now the app looks at the edge. What has a straight edge in the old picture and none in the new one
  was a window, so the new picture is the table. Where nobody has seen the table yet, it is expected to look like what
  is around it.
* **Cards prove where the table is.** A large dark window on a dark table can hide the edge of the felt, and then the
  window itself was taken for the table. Cards lie on the table, though. So where a hand has even felt all around it,
  that is the table for certain, and nothing that differs from it is taken for the table later.
* **The system's mouse pointer is not in the pictures.** What takes them leaves it out on Windows and on a Mac, and on Linux
  it is asked to. So the next points, and the others about a pointer, are for simulators that draw one of their own, and
  for a table that is shown in a remote desktop or something like it.
* **A pointer on a card does not make it a new one.** A pointer on the corner of a queen made it read as a 10
  for a moment, just while the card left of it was counted. Each card of yours lies right of those before it, so a card
  out of sight that lay right of a new one counts as gone, and the queen was counted once more when the pointer had
  left. Now it only counts as gone if the new card did not lie left of it all along.
* **A half covered card is known by its picture.** When the next card of a hand lies on a 10, what is left to see may
  read as a K. That did no harm while the hand lay still. But when it moved over, as centred hands do with each new
  card, the "K" was taken for one more card. So when something near a known card reads as another rank, the app looks
  whether the left part of that card's own picture is there, with the blank margin of the next card right behind it.
  Then it is that card. Ranks narrower than 10 pixels are left alone, because the left halves of a tiny 6, 8 and Q are
  the same.
* **A card does not change its mind under a window.** If a known card reads as another rank for good, the app corrects
  it. Not while something covers most of the table: then what reads differently may be a card of the next round already.
* **A rank ends where blank paper goes right across.** Every card throws a light shadow on the one below it. When a dialog
  darkened the page, that shadow joined a 7 with the suit below it. The 7 of another player then looked as high as one of
  yours, and was counted once more. So if a rank is found both with and without what is below it, and there is blank paper
  in between, it is taken without. At 60 darkened copies of your trainer's table, 20 of 2,254 cards looked too high
  before, and none does now.
* **A reading that was thrown out has no say.** When you split to four hands at your trainer's table, the cards of the
  player beside you cover the left margin of your first card. There the app looks for the rank in many places and sizes.
  The left half of a 9 looked like a Q. That reading was thrown out, because a rank has blank paper on its right or
  below it, and the whole 9 was found. But the Q still had its say about the name. So the 9 was called a Q, and
  that was counted as a new card. Now only what can be a rank is compared. The 48,489 cards of 36 other games are all
  read as before.
* **What is read right where a known card lies is that card.** Whose a card is was told by the size of its rank alone.
  But the mouse pointer can join a rank with its suit, and something can cover a part of it. Then a small card of
  another player looked as large as yours, or yours as small as his. The same happened to cards beside the boxes that
  you drew, such as the dealer's fourth one. The card was counted once more, or as the other rank that it looked like
  for that moment. Now it stays the card that it was, if it was there in the last picture or a part of it can still be
  seen. Otherwise it has been taken away, and your split hand may lie there now. A rank that is half covered when it is
  first seen looks larger later, too. Then the card beside it tells which of the two sizes is the right one.
* **The pointer on a rank does not make another card of it.** In 16 made-up games the mouse pointer wandered over the
  ranks on purpose, and 4 of 867 cards were counted that were not there. The pointer and the rank under it can look like
  another, larger rank a few pixels beside the real one. So a 7 of another player was taken for a new 9 of yours. Now
  what shares at least half of its place with a known card is that card. Two ranks that can both be seen never do that.
  If the cards beside the known one have gone with the same picture, the next round lies there, and it is a new card.
* **A card that landed under the pointer is corrected once it can be read.** An 8 was counted as a 3. All pictures since
  then had a say in whether that was wrong, and with the pointer near it the app was less sure of the 8. So it stayed a 3
  until your next card covered its neighbour, and then the 8 was counted as one more card. Now the three latest pictures
  decide. A hand that makes room says nothing about what was read long before that. And a corrected card is measured
  anew: if it only looked as large as yours together with the pointer, it goes to the player it belongs to.
* **A card on which others lie has arrived.** A card may stop for a moment on its way. It is counted there, and taken
  back when it turns up further on. In a long hand of another player, a covered 2 could be read in a single picture, just
  before the dealer got a 2. So the app thought that the 2 had flown on, and took it off the count. That was one of 638
  cards in 12 games in which every pair was split.
* **A place starts afresh when its card has moved on.** At a quick table every hit lands where the one before it lay a
  moment ago, as the hand moves over for it. What had been read there counted against the new card, so that one had to
  be seen in three pictures. When the pictures came slowly, a 5 of another player was covered before that, and so it was
  missed. Now only what is read there since then counts.
* **A "card" of another size is asked about.** All ranks on one side of a table are about equally high. If one is less
  than 0.7 or more than 1.45 times as high as the last ones there, it counts, but the app asks. That is how a number on
  a badge, cut off by the edge of another window, was found out.
* **None of the app's own windows is read.** Not only the panel and the pad: the word "reshuffle" in the settings
  window was once taken for a shuffle.
* **Which cards belong together** is worked out from where they lie and in which order they came. Two groups
  count as a split only if the first two cards were a pair.
* **A split hand has not moved if something lies over the table.** When one of my split hands is over and taken away,
  some tables move the other one to its place. A window that goes from one hand to the other looks the same, above all
  when both begin with an equal card. So it counts as a move only if nothing speaks for a window: no card of the dealer
  or of another player went at the same moment, and there are not more cards at that place than the other hand can have.
* **A new deal can look like the last one.** On a table without animation, about one deal in a thousand brings the same
  ranks to the same places, from one picture to the next. Suits do not matter for the count, but there they are
  compared: another colour or another shape means other cards. The order of dealing helps as well: nobody gets a card
  after the dealer has drawn, and a hand grows only at its end. If nothing at all tells the two deals apart, the last
  round seems to go on until somebody gets another card, and up to four cards can be missing from the count.
* **Equal ranks are looked at together.** When a hand moves, one 8 can be taken for the other. That does not matter for
  the count, but then a card seems to have changed its suit. So the app does not ask that of a single card. It asks
  whether the suits of all known cards of the rank go with as many places as seem to be theirs. Three rules that each
  looked at one card were replaced by this one: each of them took a few deals for another one, or missed one.
* **Tables are cleared in different ways:** everything at once, hand by hand, or card by card, with what is left of a
  hand laid out anew each time. What is left is not the next deal: since the picture before, one card has gone, and the
  others are the same ones in the same order. A new deal takes the place of all cards at once. Another player's card
  that stays longer than mine and the dealer's belongs to the old round, wherever it moves. When a new card is dealt
  beside it, it was a new one as well, for an old hand gets no more cards.
* **A stranger among cards that are leaving goes with them.** When a simulator stutters while it clears the table, all cards
  hang in the air for a moment. They are followed from their places, so none of them is a new one. But what shows of a 6 or
  a queen between the others looks like a 10 there, and that one could not be followed, so the whole round was counted
  again. Now what cannot be followed leaves as well, if three times as many cards beside it do, and lie where no hand lay.
  The next round is dealt to where hands lay, so it still counts at once.
* **A hand that was taken off the table gets no new card.** If a hand that is over is cleared at once and another one is split
  again, the next card can land exactly where one of the old hand lay. It belonged to that hand then, and was missing in
  yours.
* **No card of yours goes to another player.** If you split a second time at your trainer's table, all hands move over, and
  cards of the next player that lay under one of yours come to light in another place. If a card of yours with the same
  rank went out of sight at the same moment, that one seemed to have gone there, and the player's own card was counted
  twice. Of 240 made-up games in which every pair was split, 39 had a wrong card in version 1.4. Now 4 have one. In two of
  them three equal cards lie side by side in one hand, which the printed total settles.
* **Of a hand that has closed up, the suit is asked, too.** In a long hand only the last card can be read, and the next one
  lands where that lay or the one before it did. On a slow computer there is no picture of the moment between. So a card
  of the same rank there is a new one if it has another suit, or if the last one had been covered as well.
* **Shuffles** are noticed by the words on the table, by a look that you have taught the app (by pressing
  "Shuffle"), and by common sense: no shoe has 40 aces. When in doubt it asks.
* **Only what was dealt face up counts.** A dealer's card that is never turned over stays unknown, as in a casino.
* **What it cannot read well**, found in tests with made-up tables: letters only three pixels wide, very small
  slanted ones, white cards without an edge on a white table, and ranks that are more than half covered. Also ranks
  that touch the upper edge of a card without a border which lies on another white card: only a faint shadow shows there
  that the card begins. If it is unsure it asks. If it is wrong you can correct the card with a click. Ranks lower than
  9 pixels were not tested, and some of them are missed or misread.
* **A result banner across the cards can still add a card.** On 14 practice shoes (seed 1972530, 3,453 cards) it
  happened twice: an ace with its upper half under the banner was read as a 2 without a question, and two letters of
  "Stand-off" were taken for a jack, which the app asked about. Undo, or a click on the card, puts it right.

* **The totals that the table prints are a second witness.** A 3 taken for a 5 cannot be told from the card alone, or it
  would not have been misread. But a table that says 13 beside a 10 and a 5 settles it. So the app reads the numbers
  near the hands with a small network of its own, trained on numbers in many fonts, on badges and on the bare cloth.
* **Nobody has to say where the totals are.** Tables print them above, below, beside or on top of the cards, next to
  bets and payouts. A place is trusted once the number there has been right for four hands that made three different
  totals, and for half of the latest hands. Until then nothing is concluded from it. My hands, the dealer's and the
  other players' have places of their own. At first it had to be right for three quarters. But a total seems to be wrong
  whenever a card is missed, and so the check fell silent after every third hand with a missed card, just when it was
  needed most.
* **A total corrects a card only if there is one good explanation.** For every card the recogniser says how likely each
  rank is, and the total leaves only some combinations. If one of them has at least 95% the card is changed, also one
  that the app was not sure about, and the question about it goes away. Otherwise the panel asks. Two misread cards in
  one hand, a card that was missed and one that was counted twice are possible explanations as well, so a misread is
  never invented to make a sum fit.
* **What you said about a card stands.** A total never changes a card that you typed, corrected or confirmed. If it does
  not fit then, the panel asks once, and **Leave it** ends that. Undo takes the **Leave it** back. A card that you have
  typed in may be in the total already or not yet, so it is only held against a total that fits neither way. Then the
  question is about that card, because a wrong key is hit more often than a clear card is misread.
* **Cards that have made a total are not blamed for the next one.** They were right a moment ago, so another card was
  missed. That card stays the proposal until you have added it or the total fits.
* **A total has to stay for 0.9 seconds before it can contradict the cards,** because some tables count up a moment
  after the card has landed, and many replace the total by the result at the end of the round.
* **Half a total is none.** The mouse pointer lay on the second digit of a "22" when it was read for the first time, so
  the app read "2", and as the 2 looked the same later on, it asked why the cards make 22. Now the space beside a number
  belongs to its look, so that it is read again when the pointer has gone. While the pointer stays there, a number that
  is only one end of what the cards make does not count, unless it stands free: a whole number lies in the middle of
  some space, half a one has something close to it on one side. That tells 97 of 100 half numbers at random tables. A
  ten that was counted although it is not there makes 15 out of a 5, too. Then the 5 stands free, and the app asks.
* **Every further card is checked as well.** In the beginning nothing more was read beside a hand once its total had
  been right, and so a hit card that was missed was hardly ever mentioned. Now the app goes on reading. Tables count a
  card while it still flies, so the camera has 1.5 seconds to find it. If the table still shows the total from before
  the latest card, or that of the pair that has just been split, it always gets 2.5 seconds to catch up. And if exactly
  one more card explains the new number, it is proposed even if the number stood there for a second only, because the
  dealer began to draw.
* **Hands of five cards are checked, too.** From the fifth card on, other players' cards lie so close at your trainer's
  table that most ranks in the hand cannot be read any more, and such a hand was left out. Now it is compared with its
  total as well, if each of those cards went out of sight when a later one came.
* **A total can tell which card was seen only for a moment.** What was read clearly beside a hand, but for too short a time
  to be counted, is kept in mind. If the total says that exactly this card is missing, it is counted without a question.
  It has to wait as long as with any other total that does not fit: a card may still be on its way, and then it would be
  counted twice.
* **One missed card cannot be noticed by the total:** a ten in a soft hand. A table that said "4/14" says "14" then, and
  that is right for the cards without the ten, too.
* **A 16 beside a single 8 can mean two things.** If a pair of 8s has just been split, it is the old total, and the table gets
  2.5 seconds to catch up. If nothing was split, a second 8 has been missed. At first both had to wait that long, and at
  a table that had taken the cards away by then the missed one was never named.
* **Corrections that came from a total are not used for training.** They are right nearly always, but training pictures
  have to be right always. Only what you click is kept.
* **The table's own count is not used,** although your trainer prints one (**RC**). It hides the count in some of its
  modes, counts a card at another moment than the app does, and comes from nowhere near a hand, so that one wrong digit
  could not be told from a missed card. The totals beside the hands say which card is wrong.
* **The number reader has seen digits that few fonts have:** a 3 with a flat top, and a 1 that is only a bar with a
  short flag. In the third training, such a 1 was added. In fonts that the reader had never seen, 98.5% of the
  characters were then right instead of 97.0%.
* **One odd picture does not change how large a card is.** When a table fades its cards out, something beside a rank can
  be taken for a part of it for a picture or two, and the card then looked like one of another player. So its height is
  the middle one of the last five readings in which the card was as wide as it is now.

## Other players, splits and doubles

* **Cards of another size are another player's.** Many simulators draw the other players' cards smaller, and they can
  lie inside the box that was drawn for your own. A card that is under 0.83 times as high as both yours and the
  dealer's is counted as another player's, wherever it lies. This only applies once two sizes have been seen at the same
  time, so a table that shrinks all cards as a hand grows is read as before. J and Q say less than the other ranks,
  because in some fonts their tail makes them look up to 1.35 times as tall. One that is taller than that makes a small
  card still shows that mine are large. Where its height leaves it open, a J or a Q goes with the card beside it.
* **A 2 or a 10 that is printed low is no small card.** Some fonts, such as Georgia, have digits of different heights. A 2
  and a 10 are only about 0.78 times as high as the other ranks then, and mine were taken for another player's. In bold
  print they are wide for their height as well, which gives them away. In thinner print the card beside them decides,
  unless they are so low that they must be small. And after two of them in one hand with other ranks the app knows how
  this table prints them. At your trainer's table they are as high as the rest, so nothing has changed there.
* **While the table draws my own hands smaller, size says nothing.** Some tables shrink the hands of a split. A J with a
  tail in them looked as tall as the dealer's cards, so the rest of the hand looked like the small cards of another
  player. Now, as long as one of my cards is drawn smaller than when it was counted, no card changes its owner, and a new
  one belongs to the hand beside it. Tried with 800 random games that mix split hands, tails and other players' cards
  of six sizes: 799 ended with the right count. Before, about one in four of those with smaller split hands did not.
* **At such a table a full-size card in my row is mine, inside the box or not.** Split into three or four, my hands can
  spread beyond the box drawn for them. Their cards then read as other players', and a round could be counted twice.
* **A place that reads differently for good starts its clock again.** When what is left of a covered card reads vaguely
  as something else and another card then slides onto it, the new card has not been there long enough to rename the
  covered one.
* **Cards on their side are looked for only where one of yours can lie.** The picture is turned both ways and read again,
  which takes twice as long as reading it upright. So it is done only for paper that no upright card accounts for, that
  has blank space on it, and that is no farther from your box than a card is high. A card counts as yours only if its
  rank is in the box. One that lies on its side and comes third is taken for a double, because that is what it means at
  the tables that do this. Turned, a mouse pointer or the text on a button can look
  like a letter, so it is taken for a card only if it has the shape of the cards that stand upright: as long as they
  are high, and its rank as large. That also means that a card on its side is read only once an upright card is there.
* **A card that other cards carry along is not counted again.** When a hand moves and one of its cards is covered, the
  covered one is moved in the books with the rest.
* **Half of a split pair can go under another player's card.** Split into three or four, a hand can reach the cards of
  the players beside you, and the new hand slides under one of them. The pair still counts as split if the other card
  is left where it was and a card comes beside it. A card that went under like this keeps its count and its rank. It is
  not moved to a card that looks like it, and not read again while it is covered.
* **A card that was there all along is not the one that left.** If a card vanishes and one of the same rank lies
  somewhere else, it is only the same card if the second one appeared after the first was gone. Before, a queen that
  had been beside another queen for some time could be taken for it, and one of the two was lost.
* **The order of split hands is learned, not set.** The hand that gets its second card while another still waits for one
  is played first. There is no setting that the user could get wrong. Until the first split at a table the app assumes
  the usual order, left to right. Hands that are filled within a second of each other were dealt at once. Then nothing
  has been played yet, and the first one in that order comes first.
* **Two split hands are called Left and Right.** "Hand 1" read as "the hand I play first", which at a table that plays
  from the right is the other one.

## Money

* **The next bet is sized from what there is now.** The balance starts at the bankroll of the settings, follows the
  results, can be corrected, is kept between starts, and starts afresh when the bankroll in the settings is changed.
  The limits stay the same: half Kelly, at most 2% of the balance, within the table limits.
* **The bet is assumed.** The app cannot click and cannot see your chips. It takes the bet that it suggested when your
  first card of the round appeared, the table minimum if it said to sit out, or what you told it, for one round.
* **What a round came to is worked out from the cards and nothing else.** If they do not show it (the dealer's hidden
  card never turned over, a card of yours missed), the round is left out and the panel says so. Nothing is guessed.
  The balance is worked out anew from all rounds that the app still knows, so that Undo or naming a card right puts the
  money right, too.
* **Hot or cold is about the cards left, not about streaks.** Hot when the edge on the next round is above zero. We
  simulated 10,000 bankrolls of 10,000, each over 10,000 rounds at six decks, H17, doubling after a split, late
  surrender, up to four hands and a reshuffle at 75%, with bets of 10 to 500 and every card read right. Sizing from
  the balance and sitting out when the edge is not positive won 0.29 per round dealt on average, and no bankroll was
  ruined. Betting by winning and losing streaks without counting lost 0.15 per round, and 616 of the 10,000 were
  ruined. The result of one hand says nothing about the next one, so streaks are not used.
* **No setting to switch the balance off.** Correct it to the number you like, or change the bankroll in the settings.
* **Playing two spots at once is not built.** Simulated with 10,000 players, a second spot when you have the edge brought
  between 1 and 3 more per 100 rounds, which is within the noise of that run. Only with a new shoe after every drop of the
  count below 0 was there more to it. And the pages of blackjacktrainer.fyi offer one spot.

## Playing better

* **Test me hides everything that gives the answer away:** the best move, the values, insurance and the bust chance. The
  chance of each card next stays, because you could work that out yourself from the cards on the table.
* **An answer is not a move.** What you say first about a hand is what you would do, whichever key you say it with. If it
  is the best move, you will hardly do anything else, so it counts as done, too. If it is not, the panel has just named
  a better one. Taking your answer for the move then booked doubles and surrenders that never happened. So the app waits
  for the cards, or for you to say it once more. Where the maths has no answer, or the next card comes before it is
  ready, nobody has named a better move, and your word counts at once. Another player's card is no such sign.
* **A right answer counts as done for the cards it was about, and for no others.** When one of them turns out to be another
  card before the game has gone on, the hand is open again and the app asks again. The game has gone on as soon as you or
  the dealer get one more card, or you have said something about another of your hands. What you say with **I did** is
  different: you know what you have done, whatever the cards are called.
* **A double click is one click.** In test me the first click on a key is the answer, and a second one would say that you
  have done it, or answer the question about the next split hand. So nothing that is said about a move counts within the
  time of a double click after an answer. Your system sets that time, about half a second.
* **An answer belongs to the cards it was given for.** A new card is a new question, and the same cards are not asked
  about twice, also when the round gets another number because a shuffle was missed. It is judged by the cards that were
  out when you gave it, so a card that somebody gets afterwards does not make it wrong. If something had covered the table
  and the round is in the log already, it is logged anew with the answer.
* **What you have seen is not asked.** That goes for a hand whose best move was on the panel before test me was switched
  on, also if it was switched off for a moment only.
* **Undo takes an answer back,** and leaves the cards alone. It does not count then, but the hand is not asked about
  again if the best move has been shown.
* **The log keeps what you said, the money follows what was done.** After the panel has shown the best move, playing it
  says nothing about what you know. The balance and the mistakes in the session report go by the table, though: a bad
  answer costs nothing if the right move is played.
* **The review shows all sessions first.** One session has hardly enough moves for a habit. It asks the log only while
  its window is open, and only when something was written there, on the thread that works with files.
* **Habits are grouped by hand, dealer's card, your move and the best one.** Standing on 16 against a 10 where the count
  said hit, and hitting it where the count said stand, are two different mistakes.
* **The practice asks for real hands from the log,** with the values from then. Nothing is worked out anew, so the
  answer is the same as on the day, also after an update or under other rules. What you answer is not logged: a move
  that the window has just explained to you is no decision at the table. What was wrong comes again at the end, and only
  first answers count for the score.
* **A round that was read wrong can be taken out of the log for good,** with all its moves, since none of them was made
  with the cards that the log names. It takes two clicks. For a round of the present session, the report forgets its
  mistakes, too, also if the round was put right in the meantime and stands in the log with other moves or another
  number. The reports of earlier sessions keep theirs: their files are not rewritten.
* **The report takes a result apart into three:** what the bets were worth when they were made, what the moves gave up,
  and the rest, which is luck. The worth of a bet is the edge of the next round that the panel showed at the deal. The
  round that begins before the maths is ready takes the edge of its neighbour.
* **The range of normal luck is 1.96 standard deviations either way,** from the variance of each round and the bet on it.
  In made-up sessions (4,000 each of 5, 20 and 60 rounds, 1,500 of 200) between 93% and 97% of the results ended
  inside, with equal bets and with very different ones. For one or two rounds it is only a rough guide.
* **"Rounds before skill weighs as much as luck"** is what card counters call N0: the variance divided by the square of
  the average. From 20 rounds on the report names it, rounded to two figures, because an estimate has no more to offer.
* **Rounds with an unknown end are left out and counted.** They are not left out by chance: that you bust always shows,
  while other ends may not, so what is left looks worse than it was. If more than a tenth of the rounds is missing, the
  report gives no verdict on luck.
* **Moves that were not logged are counted, too.** While the log is off nobody knows what a move gave up, so a mistake
  ends up among the luck. The report says how many such moves there are. If they are more than a tenth, it gives neither
  a verdict on luck nor an outlook.
* **The bet is taken as suggested unless you name another one,** and the report says so below the chart.
* **Correcting the balance by hand is not part of the report.** It is neither a bet nor luck.
* **A session is one start of the app.** Each has a small file of its own in the folder `sessions`, written anew after
  every round, so that a crash or a damaged file costs one session at the most. The report reads the others when it is
  first opened, in small steps, so that the panel does not stand still: 200 sessions of 100 rounds take a second. A file
  that makes no sense is passed over with a line in `app.log`.
* **"This session" in the review is what this copy of the app has logged,** known by the lines it has written and not by
  the time. So neither a clock that is set back nor a second copy of the app changes it.
* **The chart has no colours,** because a colour on the panel always means a move. The result is a bright line, what was
  to be expected a dashed one (the worth of the bets less the mistakes), the range of luck a shaded area.
* **New windows open where they cover the least of the others:** the right-hand corners first, then further left. Their
  places are not kept for the next start, since they are opened now and then.

## The panel and the table

* **The small panel is the same window, not a second one.** The move stands in the same place in the same size, so the
  eye finds it there. It is always 300 x 238 pixels and never grows, because it may lie close to the table: what needs
  you (a question, or the keys of test me) takes the place of the figures until it is answered. A question about a card
  on which the move hangs comes before the keys of test me, every other question after them.
* **Insurance is said in the line below the move,** as there is no row for it: **Take insurance first.** or **Skip
  insurance.** In test me it waits like the move does.
* **Each size has its own place on the screen,** since the free corner that holds the small one is often too low for the
  full one. As long as one has no place of its own, it opens in the corner where the other one was.
* **Our windows give way to the cards, and never to you.** A window moves only when the table has just been chosen or
  has moved, when watching starts, and when the window itself has just been opened or unfolded. Somebody who drags the
  panel onto the table sees a warning, and nothing moves.
* **What has given way comes back.** The place that you gave a window stays its own: it returns there as soon as the
  table has left it, and opens there the next time. Only when you choose a table, the place beside it becomes the
  window's own. In between it stays where it is as long as the cards can be seen: it does not trail the table.
* **A window that you have dragged onto the cards may stay on them** when the table moves a little. It gives way when it
  would cover a tenth more of your area or the dealer's than when you put it there.
* **Right after the table was chosen it gives way to all of the table, later only to the card areas.** Cards of other
  players count, too. But a panel that hops away from an empty corner of the table at every start would be a nuisance.
* **The screen and the windows are measured in different units.** At 150% in the Windows settings a window of 300 units is
  450 pixels wide, and the screen is captured in pixels. A Mac captures it in the same points in which its windows are
  measured, however sharp the screen is. Tried on pretend screens of both kinds: in 300 places each, no panel ended on
  the cards where there was another place.
* **It goes to the nearest place that is good enough, on the same screen.** So you find it where you expect it. A second
  screen may be switched off, or stand where nobody looks. If no place is free, it covers the other players' side
  rather than your cards: a tenth of a card area weighs as much as the whole rest of the table.
* **It does not fold by itself.** When the full panel has to cover cards, the warning names the arrow that folds it.
* **A question never hides that the table cannot be seen.** The small panel has no room for a question and the message at
  its foot. So the first sentence of a warning then stands before the hand in the line below the move: a move that is
  given for cards which lie there no longer is worse than a question that waits. Whatever is no warning stays hidden.
* **It also says when it may hide cards of other players.** They are missing from the count just like yours. But the panel
  stays where you put it, for a table can have players everywhere. What counts is where cards of others have been seen.
* **No message is cut off, in either size.** A test goes through every sentence that the app can say, with the longest
  words that can be in it, and measures it in both panels. It also fails for a new sentence until somebody has said how
  long that can get. On real Windows computers the letters are a little wider, which brought out one more.
* **No message tells anybody to install "blackjack-coach" by that name.** One did, for the hotkeys. The app is in no
  package index, and somebody else could register the name there. The message now names the place in the README, which has
  the right command for each system.
* **No warning in the small panel is cut off.** While it asks about one of your cards, there are two lines for the
  question's hand and the warning. So it leaves out the details of the warning and the total of the hand, which is in
  doubt anyway.
* **The questions come in the order in which they matter for the present move.** First whether it is still the same
  round, then the cards and totals of your hand and the dealer's first card, then everything else. *Check the cards*
  stands beside the move as long as the table prints another total for the hand, whatever is asked at that moment.
* **The spoken move says what the panel shows, when the panel shows it.** One phrase for each hand of cards, off until you
  switch it on. *Split the pair* instead of *Split*, which sounds too much like *Hit*. If a card of the hand is in
  doubt, it says *Check the card* instead of a move that may be wrong.
* **The phrases are recordings, and it speaks on Windows only.** There Python can play a sound by itself. On other
  systems that would take a much larger package or another program, and the app starts none. The recordings were made
  with a voice in the public domain; `app/recordings/ABOUT.txt` says how. No voice of the system is used, because what
  is installed differs from computer to computer.

## When something goes wrong

* **"Report a problem" makes one file and leaves it on your desktop.** There you see it and can attach it to a message. The
  app does not open the folder or send the file, because it starts no other programs and uses no network, and it stays
  that way.
* **The game can be played again from it.** Until now a fault had to be found from a description or a video. The file
  holds every card that was reported and every click, in order, and a game that gets the same once more ends the same.
  After a repair the same file shows whether the fault is gone.
* **The pictures are kept as they are, without loss,** since a 3 and a 5 may differ by a few pixels. So there are only the
  last 14 in which something happened. If they take more than 16 MB, the oldest are left out, and the file can still be
  attached to a message. What was read in them is always there.
* **Your user name is taken out of the texts,** as it is part of the path of every file that the log speaks of.
* **A damaged file is put aside, not lost.** If a file of the app cannot be read, it gets another name, and the app goes
  on without it. Such a file is now read as a whole before it is opened, because Windows lets nobody rename a file that
  is still open. This came out only when the tests ran on Windows.
* **A file that another program holds is not a damaged one.** A backup or a virus scanner can keep a file for a moment, and
  Windows then lets nobody else read or replace it. The app tries again for a second. If the settings still cannot be read,
  it starts with the usual ones, says so, and writes nothing over yours. The same goes for the balance, for what it has
  learned from your corrections, and for the look of a shuffle.
* **Small things do not stop the app from starting.** If it cannot write its log, it goes on without one and says so. If the
  computer went off in the middle of a start, a sign that the app is running can be left behind without saying which
  program left it. After a minute it counts for nothing.
* **One can go back to version 1.4.** It refuses a settings file with anything in it that it does not know, and then uses
  the usual settings: 8 decks instead of six, no table and the balance of the first day. So what is new since 1.5 is
  written into a second file (`settings-since-1.5.json`), and what cannot be read in that one is left out.

## Technology

* **PySide6** for the windows: real always-on-top support on all three systems, free licence, wheels.
* **OpenCV plus a small numpy classifier** instead of a neural-network framework: installs in seconds, reads a
  frame in milliseconds, and can be retrained from your corrections on an ordinary computer.
* **numba** for the maths: exact EVs in milliseconds and millions of simulated rounds per second, without a
  compiler on your machine. The first start compiles for a few seconds, then it is cached.
* **Python 3.12 to 3.15**, because current scikit-learn and numpy need at least 3.12.

## Installing and updating

* **One file to double-click: `install.py`,** since version 1.6. Smart App Control of Windows 11 blocks programs without a
  signature, and scripts from the internet such as `.bat`, `.cmd` and `.ps1`. Python files are not on that list, and the
  Python that opens them is signed. An installer as a program would need a signature that we do not have.
* **It asks nothing of the app.** The app still contains nothing that could use the internet or start a program, and a test
  holds that. So it cannot tell you that there is a newer version. **Update Blackjack Coach** is a program of its own that
  looks on GitHub, and only when you open it.
* **Everything goes into one folder in your home folder,** `BlackjackCoach`. There it can be found, and deleted. In
  `AppData`, where such programs usually go, the older Python from the Microsoft Store puts new files in a place of its
  own, where no icon would find them.
* **Every version has a place of its own in it.** The icons start a new one only after all its parts have been fetched and
  loaded once. So an update that fails leaves everything as it was. The version before stays, with an icon of its own, and
  older ones are deleted.
* **The parts get the versions that were tested** (`tested-versions.txt`). A newer one may behave in another way. And
  files that hardly anybody has yet are what Smart App Control distrusts.
* **scikit-learn and scipy are no longer installed.** Only the training of the strategy learner and the checks need them.
  scikit-learn is the part that Smart App Control once blocked.
* **The maths is compiled during the installation,** which used to slow down the very first start.
* **No hotkeys from the installer on Linux.** They need a part that has to be compiled there first, and not every computer
  can do that. The README says how to add them.

## Platforms

* Developed and tested on **Linux (Ubuntu 24.04, X11, under a virtual display)**.
* **Tested on Windows since version 1.5,** on computers that GitHub lends out for it (Windows Server 2025, which has the same
  parts as Windows 11). All tests run there, and the app plays at the practice table in a real window.
* **29 of the 9,032 tests fail on Windows,** 21 of the reader and 8 of what uses it. The practice tables are drawn with the
  fonts of the system. On Windows these are others than those that the reader was trained with, and the failing tests
  ask for hard cases: a ten whose 0 is half covered, a total in Georgia, Impact or Cambria, a message over a part of the
  cards. They stay as they are, and none is skipped. Training with the fonts of Windows would be the repair. If the tests
  of the windows use the real screen there instead of an invisible one, 13 of 1,265 fail, because they move a made-up
  mouse pointer or count on a screen of 800 x 800.
* **On a Mac only manual mode is tested.** GitHub's Macs have a screen of 1024 x 768, too small for a table and the panel
  side by side.
* numba no longer supports Intel Macs. Wayland blocks screen capture for all programs of this kind; manual mode works there.
* **These tests are not started by every change.** The files for it lie in a branch of their own (`wip/windows-check`), so
  that nobody who copies the project gets mails about runs that they have not asked for.

## How the checks were run

* **Seeds decide the made-up tables, cards and shoes.** Training used seeds below 1,000,000 and all tuning seeds
  from 1,000,000 to 1,999,999. Every official check got seeds that had never been used before, and none was
  repeated with the same ones. All of them are listed here, with their results:

| Official check | Seeds from | Single pictures | Whole shoes |
|---|---|---|---|
| First | 2,000,000 and 2,500,000 | 99.48% of 13,029: passed | 12 shoes, 2,964 cards, none missed, none twice: passed |
| Second | 3,000,000 and 3,500,000 | 99.76% of 13,135: passed | 12 shoes, 3,056 cards, none missed, **one counted twice: failed** |
| Third | 5,000,000 and 5,500,000 | 99.75% of 13,298: passed | 14 shoes, 3,479 cards, none missed, **one counted twice, one false shuffle: failed** |
| Fourth | 6,000,000 and 6,500,000 | 99.62% of 13,061: passed | 14 shoes, 3,404 cards, none missed, none twice, 13 of 14 shuffles noticed and 1 asked about: passed |
| Fifth | 7,000,000 and 7,500,000 | 99.79% of 13,157: passed | 14 shoes, 3,376 cards, none missed, none twice, 12 of 14 shuffles noticed and 2 asked about: passed |
| Sixth, after other players, sideways cards and more splits | 4,500,000 and 4,700,000 | 99.80% of 13,247: passed | 14 shoes, 3,531 cards, none missed, none twice, 13 of 14 shuffles noticed; **the other one was not asked about** |
| Seventh, after the fixes that the last checks and a second review led to | 8,000,000 and 8,500,000 | 99.83% of 13,213: passed | 14 shoes, 3,436 cards, none missed, none twice, all 14 shuffles noticed: passed |

* **The first check was too easy.** All its shoes had sliding cards. On tables without animation, where cards appear
  from one picture to the next, the app miscounted now and then. So the second check mixed both kinds, and after
  the failure the cause was fixed, along with fifteen rarer ones that turned up in a simulation of 1,190 shoes.
  The third check added windows of 1.5 to 4 times the usual size.
* **What went wrong in the third one.** Another player got five cards from one picture to the next. His hand moved so
  far that one of his old cards was taken for a new one. And a banner "You win 25", half on top of a card, was read
  as "shuffle". A simulation of many thousand further rounds then also showed the new deals that look like the last
  one. The reader of shuffle words was trained afresh with more banners, above all with those that it had got wrong.
* **Why there was a fifth one, although the fourth had passed.** Its pictures showed a few cards that were not there: a
  card's border taken for a 7, stripes on a card's back for an 8, an upside-down 6 for a 9. After the repair the code was
  no longer the one that had been checked. Pictures of the fourth check were used for that repair, so the fifth got
  tables of its own.
* **The end-to-end check judges by the dealt cards alone.** The mock table writes down what it deals and when, and a
  separate program compares that with everything the panel showed: cards, count, advice, bet, log and times.
* **The checks also ask whose the cards are.** Until version 1.5 the two checks with moving cards and with moved windows
  compared nothing but the count. That stays right if a card of the dealer's is taken for another player's, or if a split
  is not noticed, but the advice is wrong then. A reviewer gave every card to the wrong person, and both checks passed.
  Now they compare what everybody has with what lies there, at each of my decisions and when the user goes on with a
  game that was hidden. Half of the tables look and play like that of blackjacktrainer.fyi. At once this showed three
  more ways in which a card was counted twice when a simulator freezes for a moment.
* **Nothing in the app can act.** A test reads the whole source code and fails if any part could click, type, start
  programs or use the network. There are two exceptions, both in `verify/`, which is only there for checking: the
  end-to-end check plays the user, by pressing the keys of the app's own pad, and the checklist starts the checks one
  after the other. A second test makes sure that the app never loads them.

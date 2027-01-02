# Blackjack Coach

A small panel that sits beside **your own play-money blackjack simulator**, watches the table, keeps track of every
card and shows the best move, what it is worth, the chances of the next card, the count and how much to bet.

![The panel beside a table. It says: Double, 10 against 2.](docs/images/panel-beside-table.png)

* It only gives advice. It never clicks, types or places bets, and it contains nothing that could.
* It never claims to know the next card. A shuffled shoe is random. What it shows is the exact chance of every card,
  worked out from the cards that are left.
* It works in two ways: it can **watch the screen**, or you **enter the cards yourself** on a small pad. Everything
  works either way, and you can switch at any time.
* Everything stays on your computer. The app does not use the internet.

> **For play money on your own simulator only.** Do not use it in a casino, online or not. Casinos forbid such
> programs, and in some places the law does, too. Keep it off ranked and daily leaderboards as well: those ask for your own
> play.

**Contents:** [Install](#install) · [Start](#start) · [Try it first](#try-it-first-with-the-practice-table) ·
[Choose the table](#choose-the-table-on-the-screen) · [Splits and other players](#splits-doubles-and-other-players) ·
[Read the panel](#read-the-panel) · [Missed cards](#cards-the-screen-misses) · [Your bankroll](#your-bankroll) ·
[Play better](#play-better) · [Manual mode](#manual-mode) · [Settings](#settings) ·
[Make it better](#teach-it-your-simulator) ·
[What to expect](#what-to-expect) · [Problems](#if-something-does-not-work) · [Check it yourself](#check-it-yourself)

## Install

You need a computer with Windows 10 or 11, a Mac with an Apple chip (M1 or newer), or Linux, and about 1.5 GB of free
space. You do this once.

### 1. Get Python

* **Windows:** install the [Python install manager](https://apps.microsoft.com/detail/9NQ7512CXL7T) from the Microsoft
  Store. That is all: it gets Python by itself when it is needed for the first time.
* **Mac:** download Python 3.13 from [python.org/downloads](https://www.python.org/downloads/) and open the file.
* **Linux (Ubuntu 24.04, Debian 13 or newer):** open a terminal and type

  ```
  sudo apt install python3-venv libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libegl1
  ```

If you have Python already: the app works with versions 3.12 to 3.15.

### 2. Get the app

On the GitHub page of this project press the green button **Code**, then **Download ZIP**. (If GitHub says that the page
does not exist, sign in first.) Unpack the file. That is important: on Windows right-click it, **Extract All**. You get a
folder, sometimes with another one of the same name inside. The right one is the one with `install.py` in it.

### 3. Install it

* **Windows:** double-click `install.py`. If Windows asks whether you want to open it, press **Open**.
* **Mac:** open the app *Terminal*, type `python3.13` and a space, drag the file `install.py` into the window and press
  Enter.
* **Linux:** right-click an empty place in the folder, **Open in Terminal**, type `python3 install.py` and press Enter.

A window says what is about to happen. Press Enter there and wait a few minutes while many lines go by. At the end it
offers to start the app. You can throw away the ZIP file and the unpacked folder then.

The app lies in the folder `BlackjackCoach` in your home folder, and its icons start it. Nothing else on your computer is
changed.

### Update to a newer version

* **Windows:** open the Start menu, type `update blackjack` and press Enter.
* **Mac:** open **Update Blackjack Coach** in the folder `BlackjackCoach` in your home folder.
* **Linux:** start **Update Blackjack Coach** from your programs.

It looks on GitHub whether there is a newer version and installs it. Your settings, your balance, the log and what you
have taught the app stay as they are. If anything goes wrong on the way, for example because the internet is gone, the
version that you have stays and still works.

If you do not like the new one, start **Blackjack Coach (version before)** from the same place. It finds your settings
and your balance as well.

**If you have version 1.5 or an older one,** install the new one once as described above. It finds everything again, and
you can delete the old folder.

### Remove it

Delete the folder `BlackjackCoach` in your home folder, the icon on the desktop, and on Windows the folder **Blackjack
Coach** in the Start menu (right-click one of its icons, **Open file location**). Your settings and everything that you
have taught the app lie in the [data folder](#the-data-folder).

## Start

Double-click **Blackjack Coach** on your desktop. On Linux it is among your programs.

The panel appears at the right edge of the screen, and beside it the card pad. You can drag both windows wherever you
like. They stay on top of other windows and remember their places. To end the app, press the ✕ in the panel.

**On a Mac** a terminal window opens as well. Leave it open: the app runs in it. The system asks whether the terminal may
record the screen when you choose the table for the first time. Allow it (System Settings → Privacy & Security → Screen &
System Audio Recording), then start the app again.

## Try it first with the practice table

The app comes with a practice table that deals and plays by itself. It is the best way to see how everything works. Start
**Blackjack Coach practice table**: on Windows from the Start menu, on a Mac from the folder `BlackjackCoach`, on Linux
from your programs.

You now have 60 seconds to choose that table, as described next. Then watch how the panel follows the cards.

## Choose the table on the screen

You do this once for your simulator. Put its window where you want to have it. Have a round dealt on the table, so that
there are cards to go by. Then press **Screen** in the panel. (If you want to choose again later, press **···** and then
**Choose the table on the screen**.)

The screen freezes, and you draw three boxes with the mouse. The panel and the pad are out of the way while you do.
After each box press **Use this box** or Enter.

1. **The table.** Everything inside this box is watched. Every place where a card can lie belongs inside. Buttons and
   chips do no harm, but the box should not be larger than it has to be, and no other window should lie over it. If
   your simulator shows the cards face up on a discard pile when a round ends, keep that pile outside the box.

   <img src="docs/images/choose-1-table.png" width="560" alt="A box around the whole table">

2. **The dealer's cards.** If cards lie on the table, this box and the next are already placed around them, and the
   line at the top says whose card each one is taken for, for example **Now read as: dealer 2 · yours 9 A**. Check
   that line and change a box if it is wrong. Leave room to the right for a hand of six cards. If his hand still grows
   beyond the box, the card that lies next to the others in the same row counts as his.

   <img src="docs/images/choose-2-dealer.png" width="560" alt="A box around the place of the dealer's cards">

3. **Your own cards.** Leave room for your hands beside each other, in case you split. Cards outside both boxes count
   as those of other players. So do cards that are clearly smaller than yours and the dealer's, wherever they lie, as
   the other players' cards are at many simulators. At such a table, a card as large as yours that lies in one row with
   yours counts as yours even beyond the box, where your split hands may reach. At a table that draws all cards the
   same size, this holds as long as nobody else has had a card for three rounds. If your simulator draws split hands
   clearly smaller than other cards, they may be taken for another player's: check **yours** in the panel after a
   split.

   <img src="docs/images/choose-3-my-cards.png" width="560" alt="A box around the place of your own cards">

You can drag the edges and corners of a box, or move it with the arrow keys. **Back** returns to the box before, and
**Cancel** leaves everything as it was.

**Then check it:** play one round and compare the cards in the panel with those on the table. If one is missing or
wrong, see [Problems](#if-something-does-not-work).

**The panel makes room by itself.** Nothing can be read through a window. So when you have chosen the table, the panel
goes to the nearest place on that screen where it covers none of it, or as little as possible. After that it only
gives way if the simulator's window has come to lie under it, or if it would open on top of your cards or the
dealer's, and it goes back to its place as soon as that is free again. The pad, the report and the review do the same.
Where you drag a window yourself it stays, and if it hides cards there, the panel says so. If there is no room beside
the table, use the [small panel](#the-small-panel).

Start watching at the beginning of a shoe, or right after a shuffle: the app can only count the cards that it has seen.
The best moment is between two rounds. In the middle of one, a card that lies more than half under the next one cannot
be read any more, and the app does not know that there is one.

**If you move the simulator's window, scroll the page or zoom it,** the app follows the table and says so. If it has
lost it, the panel says **The table is out of sight. I am looking for it.** and keeps the count. The app then searches
all your screens, also for a larger or smaller table, and goes on when it has found it. That usually takes one or two
seconds. Wait for it before you play on: a card that is dealt and cleared away in the meantime cannot be counted. If
you have minimised the simulator, or another window lies over all of it, take your time. It is found when it is back.

**Next time,** the app finds your table by itself, also if the browser has opened somewhere else or in another size. For
that it keeps one picture of the part of the screen that you have chosen, without cards, in its data folder
(`table.png`), until you choose another table. If a chat or a mail lies over the edge of that part all the time, it is
in the picture, too. So move it aside before you choose. The pictures that the app takes of your screens while it
searches are compared with that one and thrown away at once. Like everything else, they never leave your computer.

**Another game is not counted.** If you open another blackjack game where your table was, in another tab of the
browser say, the panel tells you that another table lies there, and waits. Go back to yours, and it goes on where it
stopped. A second page of the same site can look just like your table. The app notices that if it opens in the middle of
your round and other cards lie there. It cannot notice it between two rounds, or if that page is still empty. So keep
only one game open. If you choose another felt in your simulator, the app gets used to the new colour. Should it take
your table for another one, choose it again in the menu.

**Not every table can be found.** The app goes by what is printed on it, such as words, lines and signs. If there is
hardly anything printed on yours, or if the page is laid out differently now and not just larger or smaller, choose the
table again. You can do that at any time, even in the middle of a round: cards that were counted before are not counted
again. At a table with hardly any print, open the simulator before the app. Until it is there, print on your desktop or
in another window at that place can be taken for a card.

**If you have played a round or more that the app did not see,** press **New round** on the pad before you choose the
table again or go back to **Screen**. Otherwise the app has to find out from the cards whether this is still the same
round. If it is not sure it asks, but in about 1 of 30 cases the new cards are so much like the old ones that it takes
them for the same, and then some are missing from the count. With **New round** pressed first, that was 1 of 175. If you
noted the cards that you did not see, click any **+** on the panel, choose **Off table** and click them.

**While you play, keep other windows off the table.** Cards that are dealt and cleared away under another window cannot
be counted. And next to its edge, a letter or half a number can look like a card. If a message or a bet box appears
where the cards were, the app notices the end of the round only with the first card of the next one, a few seconds
later. Until then the panel still shows the old hand. Change the simulator's colours or card design only between
rounds: cards that change their colour on the table can be taken for new ones.

## Splits, doubles and other players

* **Splits.** After a split the panel shows your hands as **Left** and **Right** (three or four are **Hand 1** to
  **Hand 4**, from the left) and marks the one that is played now. Some tables play the right hand first. The app sees
  which side gets its second card first, then advises that hand, and puts every new card with the hand that it was
  dealt to. Each hand has its best move beside it in small letters. Click it to see the values of that hand. The next
  card that you type, and what you say with **I did**, then goes to that hand, too. A hand that is over has nothing to
  click.
* **Doubles.** Some tables lay the card of a double, or of a split ace, on its side. Such a card is read in your box,
  and if it is the third card of a hand the app takes it for a double. Where the card lies upright, see
  [Surrender and double](#surrender-and-double).
* **Other players.** Their cards are counted too, because every card that has left the shoe changes the chances of the
  next one. A card that lies on its side is read only in your box.
* **One place.** The app follows your hand and the hands that you split it into. Playing two places at the same table
  is not supported: set your simulator to one.

## Read the panel

<img src="docs/images/panel.png" width="300" align="right" alt="The panel: best move, value of each option, cards, chances, count and bet">

From top to bottom:

* **The best move** in large letters, with its value (EV). EV is what the hand brings on average, measured in bets:
  +0.737 means that on average you win 74% of your bet. It is an average over many hands. A good move can still lose.
* **Every option** with its value. The bar shows how much worse it is than the best one.
* **Why it is not the usual move.** Above the options, where the best move is not what basic strategy (the chart for
  people who do not count) does: *Basic strategy: hit. Count +3.2: stand.* Near a count of zero it says **These cards**
  instead, because then it is the exact cards left that make the difference.
* **The cards** of this round. Click a card if it is wrong, and pick the right one. A card with a question mark is one
  that the app is not sure about. The **+** at the end of each row adds a card that was
  [missed](#cards-the-screen-misses).
* **The chance of each card next**, in percent. Hatched bars are the cards with which you would bust.
* **The count.** The running count goes up when small cards leave the shoe and down when tens and aces do. The true
  count is the same per deck that is left. High is good for you.
* **The next round:** who has the edge, and how much to bet. When the house has the edge, the advice is to sit out.
* **Your money:** your balance, what you are taken to have bet, what the last round won or lost, and whether the table
  is **Hot** or **Cold**. See [Your bankroll](#your-bankroll).

### The small panel

<img src="docs/images/small-panel.png" width="300" align="right" alt="The small panel: the move, its value, the count, the edge, the next bet, balance and last round">

The arrow at the top folds the panel to a third of its height. What stays is the move with its value, the count, the
edge, the next bet and your money. What needs you still comes up in the same place: a question about a card, or the
keys of [Test me](#test-me). When insurance is offered, the line below the move says whether to take it. The same line
says when the table cannot be seen while a question takes up the rest of the panel.

The same arrow opens it again, and so does **Small panel** in the menu **···**. Each size keeps its own place on the
screen. To see the value of every option, or to correct or add a card, use the full one.

<br clear="right">

### Hear the move

On Windows the app can say the best move, so that you can keep your eyes on the cards: **···**, then **Say the move**. It
speaks once for every hand of cards, at the moment the panel shows the move: *Hit*, *Stand*, *Double*, *Split the pair* or
*Surrender*, with *Take insurance* before it if that is worth it. *Check the card* means that the app is not sure
about a card on which the move hangs, and the panel asks about it. With [Test me](#test-me) it waits for your answer.
For louder or quieter, use the volume of Windows.

### When it asks you something

Sometimes the panel asks something, right where you are looking:

<img src="docs/images/question.png" width="300" alt="Which card is this? Three guesses, all ranks, and: Not a card">

One click on the right card is enough. You can also ignore it and play on: then the best guess counts. **Was the shoe
shuffled?** comes up when the app is not sure about a shuffle. **Is it still the same round?** comes up when you have
chosen the table again, or it was out of sight, and the cards on it are not quite the ones from before.

<br clear="right">

## Cards the screen misses

<img src="docs/images/add-card.png" width="300" align="right" alt="Add to the dealer: a key for every card, Take back and Done">

The count is only as good as the cards that the app knows. So it is quick to put a missed one in, while the screen is
watched as well as in manual mode:

1. Click the **+** at the end of the row where the card belongs: **Dealer**, **You** (**Hand 1** to **Hand 4** after a
   split) or **Others**.
2. Click the card. The keys stay open for the next one, and the number keys work too (`0` is a ten). **Take back** removes
   the last one. Click **Done** when you are finished. **Off table** counts a card that has left the table and belongs to
   nobody any more: it only changes the count.
3. **Has the table already moved on?** Click **Last round** below the cards. There, **+** adds a card to that round, and a
   click on a card changes it or removes it. The arrows go further back. The count, your balance and the next bet are
   worked out again. **Back** returns to the round being played. A **+** used after the table has been cleared says
   **new round** at the top, so that a card does not go into the wrong one by accident.

**What if the screen finds the card after all?** The panel asks **The card you added?** In your own hand or the dealer's
it is counted once, unless you click **No, another**. Among the others, where several hands lie side by side, both are
counted until you click **Yes, the same**. This works for a card in the same place in the round being played.

If the screen could not see the table for a while, filling in what you missed puts the count right. The log of your
decisions stays as it was written, unless you [say what you did](#surrender-and-double).

<br clear="right">

### It checks its cards against the table

<img src="docs/images/total-question.png" width="300" align="right" alt="The table says 17. Your 10 and 2 make 12. Was a 5 missed? Keys: Add a 5, Leave it">

Most tables print what a hand makes, such as **17**, **7/17** or **9+** for the dealer's open card. The app finds out by
itself where yours prints it. That takes about four rounds. From then on it compares what the table prints with the cards
that it has counted:

* **If it is clear which card was read wrong,** the app puts it right and says so at the bottom of the panel: *The table
  says 13, so the 5 is a 3.*
* **If a card seems to be missing, or it could be one card or another,** the panel asks, with what is most likely on the
  first key. One click adds the card, changes it or takes it out. **Leave it** if your cards are right as they are.
* **If a card was seen only for a moment,** too short to be counted, and the total says that exactly this one is missing,
  it is added by itself.

You do not have to set up anything. If your table prints no totals, all works as before, only without this check.

<br clear="right">

## Your bankroll

The app keeps count of your play money and sizes each bet from what you have now. It starts from the bankroll in the
settings.

* **After each round** it works out from the cards what you won or lost, including blackjacks, doubles, splits,
  surrender and insurance.
* **It cannot see your chips and it never places a bet.** It takes the bet that the panel showed when the round was
  dealt. If it said to sit out and you played anyway, it counts the smallest bet. If you bet something else, click **Your
  bet** on the panel (or **···** → **I bet something else**) and type the amount. That is for one round.
* **To put the balance right**, click **Balance** (or **···** → **Correct the balance**). Do that between rounds: many
  simulators take the bet off the moment you place it.
* **Unclear** under **Last round** means that the cards did not show how the round ended, for example because the
  dealer's hidden card was never turned over. That round is left out. Correct the balance if you like.
* **Insurance** is counted only if you press **I did** on the pad, or its hotkey. For surrender and double, see below.
* **Hot** means that the cards left in the shoe favour you, and **Cold** that they favour the dealer. It says nothing
  about any one hand, and it has nothing to do with winning or losing streaks. When the table is hot the app suggests
  more, and when it is cold it says to sit out.
* **Alone at the table, a cold shoe is left** instead: when the true count is below -1 and nobody else has had cards for
  a few rounds, the panel says **Shuffle**. Start a new shoe in your simulator and, if the panel does not notice, press
  **Shuffle** on the pad. In a simulation with the rules of blackjacktrainer.fyi this won about twice as much as playing
  through the cold shoes with the smallest bet. Turn it off under **Settings** → **Money**, or change the count there.

The balance is kept when you close the app. If you change the bankroll in the settings, it starts again from there.

### Surrender and double

The cards do not always show what you did. A surrender looks like a stand, and a double whose card lies upright looks
like a hit. Where both are possible, the app goes by the first of these that it has:

1. What you say, with **I did** on the pad or its hotkey. Was it the wrong key? Press the right one: what you say last
   about the same cards counts.
2. What the cards prove. A dealer who stops below 17 while your hand is still in had nobody to play against, so you
   surrendered. A table that has shown a double card on its side would have done that again, so an upright card was a
   hit.
3. What the panel advised, which is what you usually do. If it has kept that to itself in [Test me](#test-me), the app
   takes the plain move: a hit, or a stand.

If you say one thing and the cards show another, the cards count: whoever gets one more card has not stood, and whoever
gets none has not hit. There is one exception: if you have said that you stood and then type in a card, the app takes it
for one that was missed before, and the stand counts.

When it takes a surrender or a double for granted, the last result is headed **Surrender** or **Doubled** instead of
**Last round**. Click it: the round says **Counted as doubled** (or what else was taken) under your hand, with a key for
the other move: **I only hit**, **I stood**, **I doubled** or **I surrendered**. One click puts the balance and the log
of your decisions right.

## Play better

Three things in the menu (**···**) help you to learn. They all go by what a move was worth at the moment you made it,
never by whether the hand was won.

### Test me

<img src="docs/images/test-me.png" width="300" align="right" alt="Your move? 16 against 10. Three keys: Hit, Stand, Double">

**···** → **Test me**. From now on the panel asks **Your move?** and keeps the best move, the values and the bust
chance to itself until you have said what you would do. Then it shows all of it, and how much your move gave up if
there was a better one. The line at the bottom counts how many you had right.

* Answer with the keys on the panel, with **I did** on the pad, or with its hotkeys. Only your first answer to a hand
  counts. A new card is a new question, and so is a card that turns out to be another one.
* If you name the best move, the app takes it as done, too. Did you then do something else? Say it with **I did**.
* After any other answer it goes by what you do at the table. The cards show a hit, a stand and a split. If you doubled
  or gave up, say it with **I did**, or [afterwards](#surrender-and-double).
* The log and the review keep what you said. Your balance and the session report follow what was played.
* If the dealer shows a blackjack just after your answer, the round is over before your move. Your answer still counts,
  and you lose one bet, whatever it was. Only an early surrender is in time and costs half a bet.
* Wrong key? **Undo** on the pad takes the answer back, and it does not count.
* If you play on without an answer, nothing is lost: the cards are counted as always. One more card is taken for a hit,
  none for a stand.
* After a split you are asked about one hand after the other. A click on the small **?** beside a hand goes to that one.

The same entry turns it off again. A hand whose best move you have already seen is not asked about.

<br clear="right">

### Review my mistakes

<img src="docs/images/review.png" width="300" align="right" alt="97.4% of the moves were best. Five habits and five hands that cost most, each with a key: Try it">

**···** → **Review my mistakes** shows what has cost you most, for this session or for all of them:

* **Costliest habits:** the same mistake, made again and again. A small one that you make every evening can cost more
  than one big slip.
* **Costliest hands:** the single moves that gave up most.

The cost is in bets: 0.368 means that this move gives up 37% of a bet on average.

**Try it** asks a hand once more, with the cards, the count and the rules from then. **Practise these hands** asks all
of them, in a new order every time, and what you get wrong comes again at the end. Nothing that you answer here goes
into the log.

**Were the cards read wrong?** Then it was no mistake of yours. Click **Try it**, answer, then click **Cards read
wrong?** and **Take it out of the log**. That takes the moves of that round out for good.

<br clear="right">

### Session report

<img src="docs/images/report.png" width="460" alt="Won 115 in 60 rounds: expected −2.63, mistakes −3.08, luck +120.71. A chart of the result against the range of normal luck">

**···** → **Session report** answers one question: was it skill or luck? It takes the result apart into three:

1. **Expected from your bets:** what your bets were worth at the moment you made them, with perfect play.
2. **Mistakes:** what your moves gave up.
3. **Luck:** everything else.

The shaded area is where 19 of 20 results end up by luck alone. In the picture, 60 rounds won 115, and nearly all of
that was luck. One evening nearly always looks like this: it takes tens of thousands of rounds before skill weighs as
much. The report says how many.

* Point at the chart to read a round, or press **Table** to see the numbers. **All sessions** puts everything together.
  A session goes from the start of the app to its end.
* It is taken for granted that you bet what the panel suggested. If you bet something else, [say so](#your-bankroll).
* Rounds whose end the cards did not show are left out, and the report says how many. It also says how many moves were
  not logged, because a mistake among them counts as luck. If too many of either are missing, it does not judge your
  luck.
* Correcting your balance does not change the report. It only knows the rounds.

The review and the mistakes in the report need the log: **Settings** → **App** → **Log my decisions and what they cost**.
It is on unless you turn it off.

## Manual mode

<img src="docs/images/pad.png" width="240" align="right" alt="The card pad">

Press **Manual** in the panel. The card pad opens, and you enter every card that you see, those of the dealer and of
the other players as well. Every card makes the numbers more exact.

1. Enter the cards in the order of the deal: your first card, the dealer's card, your second card. The pad moves on
   by itself. **Player**, **Dealer** and **Other** choose where the next card goes, if you want something else.
2. Look at the panel, make your move in the simulator, and enter the card that you get. If you like, tell the app what
   you did (**Hit**, **Stand**, **Double**, **Split**), so that it can log your decision. After **Split** the pad goes
   from hand to hand; **Next hand** does the same by hand. It starts with the left hand. If your simulator plays the
   right hand first, press **Next hand** before you enter the first card: the app remembers that for the next split.
3. Enter the dealer's other cards, and those of other players under **Other**.
4. Once the dealer has finished, just enter your next card: it starts the new round, and the pad says **Done** until
   then. Did you forget a card of the round that has just ended? Press **Player**, **Dealer** or **Other** first and it
   goes into that round. **Player** and **Dealer** are for that one card. **Other** stays chosen, as during the round,
   so press **Player** before your next card. If you sat the round out, only **Dealer** goes back to it. If the
   dealer's last card is never turned over, press **New round** first. When the simulator shuffles, press
   **Shuffle**.

**Undo** takes back the last thing, as often as you like. A card that you forgot goes in with the **+** on the panel, also
after the round is over: see [Cards the screen misses](#cards-the-screen-misses).

The pad also works while the app watches the screen. The **+** on the panel is easier there, because you choose where the
card goes.

You can do all of it with the keyboard, as long as the pad or the panel is the active window (click it once):

| Key | Meaning |
|---|---|
| `A` or `1`, `2` to `9` | ace, two to nine |
| `0`, `T`, `J`, `Q` or `K` | ten, jack, queen or king (they all count as ten) |
| `P`, `D`, `O` | next card is mine (player), the dealer's, another player's |
| `F1` `F2` `F3` `F4` | I hit, stood, doubled, split |
| `F5` `F6` | I surrendered, I took insurance |
| `Tab` | next hand after a split |
| `U` or Backspace | undo |
| `N` or Enter | new round |
| `S` | shuffle |

**Hotkeys while the simulator is the active window:** turn on **Hotkeys also work while the simulator has the keyboard**
in the settings. They are the same keys together with Ctrl and Alt (Mac: Control and Option). On Windows only the left
Alt key counts. On Linux F1 to F6 are left out, because there these keys together switch the whole screen. The app only
listens to the keys. It never presses one itself. On Linux they need one more part, which your computer has to build:
`sudo apt install gcc python3-dev`, and then, in [the app's terminal](#for-the-terminal),
`bin/python -m pip install pynput`.

## Settings

Press **···** and then **Settings**. Set the rules of your simulator first, because the advice depends on them.

| Page | What you find there |
|---|---|
| Table rules | Decks, reshuffle point, what the dealer does on soft 17, blackjack payout, surrender, doubling, splitting |
| Money | Bankroll, smallest and largest bet, how careful the bets are |
| Screen | How often the app looks at the table, and how sure it must be of a card |
| App | How it starts, hotkeys, log |

**If you play at blackjacktrainer.fyi**, one click sets it up: press **···** and then **Set up for
blackjacktrainer.fyi**. The app takes its table (6 decks, the dealer **hits** on soft 17, doubling after a split,
**late** surrender, 3 to 2, bets from 10 to 1,000, up to 4 hands), asks what your balance is there, and, if you have
not chosen a table yet, lets you choose it. The settings window has the same as a button, which fills in the fields and
keeps nothing until you press **Save**. On a computer that has no settings yet, the app asks once, when it first starts.

The site does not say when it shuffles. The app expects three quarters of the shoe, and notices the real shuffles.

For any other simulator: many print their rules above the table. Set the same here. **Surrender** comes in two kinds:
**late**, after the dealer has checked for blackjack, which is the usual one, and **early**, before. Early surrender is
rare and worth much more to you, about 0.6% of every bet.

**The panel tells you when the cards do not fit the rules**: a dealer who takes a card on a soft 17 where the settings
say he stands, or stops on one twice where they say he hits, a doubled card on a split hand where that is not allowed,
more hands than you may split to, or a split ace that takes another card. Check the settings then, or the card in the
round it names.

At first they are set to 8 decks, a reshuffle after about half of the shoe, a dealer who stands on soft 17, a blackjack
that pays 3 to 2, no doubling after a split, no surrender, a bankroll of 10,000 and bets from 10 to 500.

**One thing to check:** *Hands after splitting* is set to "2: split once". If your simulator lets you split again, choose
a higher number.

## Teach it your simulator

* **Cards:** every time you correct a card or answer a question, the app keeps the small picture of it. After some
  corrections choose **···** → **Retrain card recognition**. The new version is used only if it does better on pictures
  that it was not trained with. Otherwise the old one stays.
* **Shuffles:** the app knows the usual words, such as "Shuffling". If your simulator shows something else, press
  **Shuffle** on the pad while it can be seen. From then on the app knows what it looks like.
* **Your decisions:** the app notes every decision and what it cost compared with the best move, never whether you won.
  [Review my mistakes](#review-my-mistakes) shows where you lose the most. The same as text, or as a file for a
  spreadsheet (add `--csv moves.csv`), comes from [the app's terminal](#for-the-terminal).
* **The strategy learner:** a second, learned strategy can challenge the maths. It is used only if it beats the maths on
  shoes that it has never seen. In our own run it did not, so the maths gives the advice. The panel always says who does.
  You can repeat that in [the app's terminal](#for-the-terminal).

### For the terminal

For the few things that have no button, open a terminal in the folder of the version that you have, for example
`BlackjackCoach`, then `versions`, then `1.6.0`. On Windows open that folder in the Explorer, click into the address bar
at the top, type `cmd` and press Enter.

| | Windows | Mac, Linux |
|---|---|---|
| Your decisions as text | `Scripts\python -m blackjack_coach.learning.report` | `bin/python -m blackjack_coach.learning.report` |
| What the strategy learner needs, once | `Scripts\python -m pip install scikit-learn` | `bin/python -m pip install scikit-learn` |
| Train it | `Scripts\python -m blackjack_coach.learning.challenger train` | `bin/python -m blackjack_coach.learning.challenger train` |
| Then test it | `Scripts\python -m blackjack_coach.learning.challenger evaluate` | `bin/python -m blackjack_coach.learning.challenger evaluate` |
| The practice table, where you play yourself beside two others | `Scripts\python -m blackjack_coach.vision.mock_table --no-autoplay --seats 2` | `bin/python -m blackjack_coach.vision.mock_table --no-autoplay --seats 2` |

## What to expect

**Blackjack is a losing game, even if you play every hand perfectly.** With the rules above and always the same bet,
perfect play loses about 0.6% of every bet on average. Only the count can change that. When many tens and aces are left,
you have a small edge for a while, and that is when it pays to bet more.

How much that is worth was simulated: 10,000 players with a bankroll of 10,000 each, bets from 10 to 500, and 10,000
rounds for every one of them, which makes 100 million rounds in all.

| | Bets in every round | Sits out when the count is negative | Bets only with an edge, as the app advises |
|---|---|---|---|
| Rounds with a bet | 100% | 53% | 12% |
| Average bet | 11.38 | 12.71 | 22.10 |
| **Result per 100 rounds dealt** | **−4.06** | **+1.32** | **+2.72** |
| True value, with 95% certainty | −4.36 to −3.76 | +1.06 to +1.58 | +2.50 to +2.94 |
| Deepest fall on the way, half of the players / worst of all | 1,895 / 6,142 | 1,435 / 5,042 | 1,125 / 3,742 |
| Players who lost everything | none | none | none |
| Players who had less in the end than at the start | 62% | 48% | 42% |

So even with perfect counting the edge is tiny: less than 3 in play money for every 100 rounds, with bets of 22 on
average. After 10,000 rounds, four out of ten players are still behind. Luck decides far more than skill, even over a
long time.

**How well it reads the table.** On 3,840 pictures of made-up tables that it had never seen, 1,200 of them with fonts or
layouts that it was not trained on, it read 99.8% of the 21,000 cards right at first sight. On 14 whole shoes with 3,436
cards it missed none and counted none twice. Tiny or blurred ranks are the hardest. Your simulator may look different
from all of these tables, so compare the panel with the table for a round or two, and correct what is wrong.

**With or without dealing animation.** Up to version 1.4 a table without animation that also shows other players had a
missed card in about every second round. Now 91 of 10,488 cards in 960 such rounds were missed, and 9 were counted
twice. Nearly all of the missed ones belonged to other players at a copy of the trainer's table: there a hand of five
cards comes from one picture to the next, with half of each number covered. With the animation on, every card is seen
when it lands, so leave it on.

**If your simulator stutters,** so that a card stands still for a moment on its way, a card can still be counted twice.
Of 17,244 cards at 540 such tables, 13 were missed and 28 counted twice, so that 518 of the tables had a right count
after four rounds. In version 1.4 it was wrong at every fourth of them.

**If you split again and again,** a hand of yours pushes the cards of other players aside or covers them. In 240 games at
a copy of the trainer's table, with a shoe that dealt a pair in almost every round, 231 had a right count after three
rounds: 6 of 7,674 cards were missed, and 6 counted twice. Seven of the other nine were among the 47 games in which you
had four hands at once.

**If your computer is slow,** cards of other players can be missed. The app wants to look at the table 15 times a
second. When it could do so only four times, 11 of 5,212 cards were missed, and none was counted twice.

**The mouse pointer does no harm.** The pictures that the app takes do not contain it. Only if your simulator draws a
pointer of its own, or runs in a window that shows one, such as a remote desktop, keep that one off the cards: on a jack
it can look like a 4. In games where such a pointer went from number to number all the time, none of 3,903 cards was
missed, and 6 were counted twice.

If the panel shows a card that is not there, click it and pick **Not a card** (**Remove** for a card that you typed).

## If something does not work

### Report a problem

Did the panel get something wrong? Choose **···** → **Report a problem**, if you can while that round is still on the
table. Write a few words, such as "the 3 was read as a 5", and press **OK**. The app then puts one file on your desktop,
named `problem-` and the date. If it may not write there, the file goes into the folder `problems` of the
[data folder](#the-data-folder), and the panel says so. Attach that file where you tell about the problem. With it the
whole game can be played again card by card, so that the cause can be found.

In it are:

* the last pictures of the part of the screen that you chose, and what was read in them,
* what the panel showed, and everything that has happened in the game since the start of the app,
* your settings, and the end of the log,
* the small pictures of the cards that you corrected, and the card reader that was trained with them, if there is one,
* the versions of the app, of Python and of your system, how large your screens are, and where the windows of the app
  stood.

Your user name is taken out of the texts. The app sends the file nowhere. But if Windows keeps your desktop in OneDrive,
it goes there like everything on that desktop. If there may have been something private on the chosen part of the screen,
look into the file before you hand it on: it is an ordinary ZIP file.

### What else helps

| Problem | What helps |
|---|---|
| The panel says that one of its windows covers the table | Move that window aside: the panel, the pad, the review or the report. What it covers cannot be read. |
| The panel says that it may hide cards of other players | Move it aside, or make it small with the arrow at its top. As long as it lies there, their cards are missing from the count. |
| "Your settings cannot be read now" | Another program holds the file, a backup or a virus scanner for example. Close the app, wait a moment and start it again. Until then it uses the usual settings and saves nothing over yours. If it comes at every start, restart the computer. |
| No cards appear | Is **Screen** chosen, and not paused? Choose the table again. On a Mac, allow the terminal to record the screen. |
| A card is missing or wrong | Click it in the panel and pick the right one, or add it with the **+** in its row. If the next round has begun, click **Last round** first. If it happens often, make the simulator's window larger and choose the table again. |
| My cards show up as the dealer's or as those of others, or the panel says the boxes do not fit | Choose the table again while a round is dealt. Before you press **Use this box**, check the line **Now read as**, and drag a box if a card is in the wrong one. |
| The review shows a mistake that I did not make | The cards were read wrong. **Try it**, answer, **Cards read wrong?**, **Take it out of the log**. |
| The count is wrong | Press **Shuffle** on the pad when the next shoe begins. Until then the count includes the mistake. |
| "Is it still the same round?" | Press **Yes, the same** if the cards on the table belong to the round that the panel showed before, otherwise **No, new**. If you press the wrong one, **Undo** takes it back. |
| "Was the shoe shuffled?" comes up too often | Set the reshuffle point in the settings to what your simulator does. |
| Linux: the table cannot be read at all | With Wayland no program may look at the screen. Choose "Ubuntu on Xorg" when you sign in, or use manual mode. |
| Windows says that it blocked part of the app | That is **Smart App Control**, which refuses files that it does not know. Version 1.0.1 and later no longer load the one that it refused on a tested PC. If it blocks another one, choose **···** → **Report a problem**. If the app does not start at all, send the file `logs/app.log` from the data folder. |
| Something else | **···** → **Report a problem**, see above. |

### The data folder

It holds the settings, your balance, your corrections, the log of your decisions, the rounds of every session (in the
folder `sessions`), a picture of the chosen part of your screen without cards (`table.png`), the trained models, what the
app has noted about its own work (in the folder `logs`), and the files about problems that could not go to the desktop
(`problems`). Delete it to start from scratch:

* Windows: `%LOCALAPPDATA%\BlackjackCoach`
* Mac: `~/Library/Application Support/BlackjackCoach`
* Linux: `~/.local/share/BlackjackCoach`

### Where it has been tested

* **Linux** (Ubuntu 24.04 with X11): here it is made and checked.
* **Windows:** since version 1.5 all tests also run on Windows computers that GitHub lends out for this, with the same
  parts as Windows 11. On three of them the app also played in a real window: at the classic practice table, at the copy
  of the trainer's table with two other players, and with the card pad. It counted every card right, gave the right
  advice for every decision, and needed less than half a second for it. Of the 9,000 tests, 29 fail there. They ask for
  hard cases, such as a ten of which only a half can be seen, and with some fonts of Windows the app reads those wrong.
  No such computer has what a real PC may have: letters scaled to 125% or 150%, a second screen, a loudspeaker, or
  **Smart App Control**. If anything goes wrong there, choose **···** → **Report a problem**.
* **Mac:** manual mode works on GitHub's Macs. Their screen is too small to show a table and the panel side by side, so
  screen mode has not really been tested there.

## Check it yourself

Everything claimed here can be checked. (One of the checks plays the user and presses the keys of the card pad. It lies
in the folder `verify`, and the app never uses it.) Open a terminal in the unpacked folder. This runs all tests and
measurements one after the other, which takes about an hour and a half, and shows the results in one table (on Windows
with `.venv\Scripts\python`):

```
python3.13 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m blackjack_coach.verify.checklist run
.venv/bin/python -m blackjack_coach.verify.checklist show
```

What our own run printed is in the folder [`evidence`](evidence). [SPEC.md](SPEC.md) describes how the app is built,
[DECISIONS.md](DECISIONS.md) what was decided along the way and why, and [REVIEW.md](REVIEW.md) what an independent
review found.

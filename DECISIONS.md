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

## Cards and corrections

* Tens and faces are one value for the maths ("10" on the pad) but 13 separate symbols for recognition.
* An unsure card counts at once with the best guess and is marked, so the count is never silently behind. Your
  answer then corrects it.
* **Inferred moves.** In screen mode the app cannot see whether you doubled. If two cards became three and then
  the dealer played, it assumes the reading that costs less EV (hit then stand, or double) and marks the log
  entry "inferred". Press the button on the pad to record it exactly.

## Technology

* **PySide6** for the windows: real always-on-top support on all three systems, free licence, wheels.
* **OpenCV plus a small numpy classifier** instead of a neural-network framework: installs in seconds, reads a
  frame in milliseconds, and can be retrained from your corrections on an ordinary computer.
* **numba** for the maths: exact EVs in milliseconds and millions of simulated rounds per second, without a
  compiler on your machine. The first start compiles for up to a minute, then it is cached.
* **Python 3.12 to 3.15**, because current scikit-learn and numpy need at least 3.12.

## Platforms

* Developed and tested on **Linux (Ubuntu 24.04, X11, under a virtual display)**.
* **Not tested on Windows or macOS.** The code avoids anything Linux-only and all dependencies publish wheels for
  Windows 10/11 and Apple-silicon Macs. numba no longer supports Intel Macs. Wayland blocks screen capture
  for all programs of this kind; manual mode works there.

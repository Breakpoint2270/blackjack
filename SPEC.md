# Blackjack Coach: specification

A desktop app that watches **the user's own play-money blackjack simulator**, tracks every card and shows
live advice in a small always-on-top panel. It advises. It never clicks, types or places bets.

`src/blackjack_coach/interfaces.py` is the binding contract between the parts. This file explains it.

## 1. Ground rules

1. **No clairvoyance.** A shuffled shoe is random. The app never claims to know the next card; it shows the
   exact probability of each rank from the unseen cards. No wording such as "next card will be" or
   "predicted card" anywhere in the UI, code or docs.
2. **No fake results.** Nothing is tuned, filtered or cherry-picked to show a profit. Every simulation
   prints its seed, sample size and confidence interval, and negative results are printed like positive ones.
3. **Advice only.** No module may import or call anything that moves the mouse, presses keys or sends input
   to other windows. A test enforces this.
4. **Never learn from one hand's win or loss.** Training targets are expected values or labelled card
   pictures. The decision log has no win/loss field.
5. **Fix causes.** Never weaken, skip or delete a test to make it pass.

## 2. Parts and who owns which files

| Owner | Files | Responsibility |
|---|---|---|
| Integrator | `interfaces.py`, `config.py`, `paths.py`, `verify/`, `app/`, `__main__.py`, `tests/core/`, `tests/app/`, all top-level files | contract, session state, threads, worker processes, end-to-end checks, docs |
| A | `engine/`, `tests/engine/` | shoe maths, EVs, count, Kelly, basic strategy, simulations |
| B | `vision/`, `tests/vision/` | screen grabbing, mock table, card recognition, tracking, shuffle detection |
| C | `ui/`, `tests/ui/` | side panel, manual pad, question card, region selector, settings, hotkeys |
| D | `learning/`, `tests/learning/` | corrections, retraining, decision log, strategy challenger and its gate |

Everyone edits only their own files. If the contract is wrong or incomplete, work around it locally and say
so in the final report; the integrator changes it.

## 3. How the app runs

```
 capture thread ──frame──▶ recognition thread ──TableEvent──▶ GUI thread: GameSession ──PanelState──▶ panel, pad
 (mss, latest frame only)  (TableWatcher.process)              ▲   │                                   │
                                                               │   └──HandQuery / Counts──▶ worker processes (engine)
                         user commands (pad, panel, hotkeys) ──┘   ◀──Advice / EdgeEstimate──
                                                                   └──DecisionRecord──▶ log writer thread
```

* Capture keeps only the newest frame, so a slow frame is dropped, never queued.
* Heavy maths and all training run in worker **processes** (start method `spawn` everywhere, so everything
  handed to them must be importable by name and picklable).
* Every engine request carries the state version it was made for. Answers for an older state are dropped.
* The GUI thread never waits: no engine, vision, file-tree or training work on it.

### GameSession rules (integrator)

* A card counts when `CardSeen` arrives. A card below the confidence limit counts with the best guess, is
  marked unsure, and the user is asked. The answer relabels it, confirms it or removes it.
* `CardSeen.joins` says which hand a new player card lies on, and `HandsLayout` which cards form which hand. Two
  groups count as a split only if the first two cards of the round had equal value.
* `NewRound` clears the table but keeps the count. `ShuffleSeen` puts every card back.
* `RoundGoesOn` takes the last `NewRound` back: the table had not been cleared, something had only covered it. It names the
  cards that are on the table still, under the numbers that they had before, and pairs of numbers for those that have been
  counted a second time since. The second ones are taken back right after it with `CardRetracted`. The round goes on where
  it was, with all that the user has typed or said since, unless they have ended it themselves.
* Watching may begin in the middle of a round whose cards are known already: typed in, or seen before the table was
  chosen again or went out of sight. The first look hands over all cards on the table together. They are compared one by
  one with the known ones, and only new ones are counted. If it cannot be told whether it is still the same round,
  the user is asked, and until then the likelier answer counts.
* Seeing a card the shoe cannot contain any more, or far more cards than the penetration allows, means a
  shuffle was missed: ask the user.
* `HandsCleared` says which hands have been taken off the table while the round goes on, such as that of another player
  who has gone bust. Their cards stay counted. But a first look later in the round does not look for them, and a card
  that comes after it is a new one even if it has the rank of one of these. Before, it was taken for that one, which
  could not be seen at the first look. If a whole such hand lies there at the first look after all, it is that hand.
* `HandTotal` says what the table prints beside a hand. It is no part of the game: `Undo` passes it over, and it changes
  nothing by itself. If it does not fit the cards of that hand, `questions()` holds a `TotalQuestion`, with the command
  that would put it right, if one thing explains it. It is gone as soon as the cards fit or after `LeaveTotal`. Doubts
  about a single card of the hand are asked first.
* Undo removes the last thing that happened, whatever its source, with all that followed from it. If that was the
  answer to a question, the question is there again.
* `ReportAction` says what I did with a hand, and the last one about the same cards counts. The cards beat it: one more
  card, or two hands, show that it was not so, and at the end of the round so does a hit without a card or a split with
  fewer than four. Only a typed card does not beat a stand, as it may have been missed before. `AnswerIsDone`, for a right
  answer in test me, goes for the cards of that answer only. If one of them gets another value before the next card of
  mine or the dealer's, and before I speak of another hand, it is as if it had not been said.
* If the dealer looks for a blackjack and has one, no card can have come. So the word stays in the log, and one bet is
  lost, also after a late surrender; after an early one it is half a bet. For a hand of which nothing was said there is a
  `Draft` that was not `made`. It is no decision, and goes into the log only with an answer given in test me.
* A decision (`Draft`) is kept with the numbers of its cards, and by these it finds its hand. The number of a hand changes
  when one to the left of it is split again.

### When something goes wrong (integrator)

* `app/eyes.py` keeps the last pictures in which something happened, at most 14 of them and 64 MB, and the newest one, each
  as a `Snapshot` with what was read in it. Our own windows are painted over in them.
* `app/story.py` keeps everything that is put into the `GameSession`, without pictures, in the order in which it came. Put
  into a new game it leads to the same state.
* `AppCommand.PROBLEM` packs both, with the state and the picture of the panel, the settings, the end of the log, the
  corrections and a retrained model, into one ZIP (`app/problem.py`): on the desktop, or in the folder `problems` of the
  data folder if there is none or nothing can be written there. How things stood when the command came is what counts. It
  is written on the thread for files, all at once or not at all, and nothing is sent. The home folder is replaced by `~`
  in all texts, also where JSON writes its letters as codes.
* `python -m blackjack_coach.verify.problem FILE.zip` reads the pictures again and plays the game again. It treats the file
  as somebody else's: it unpacks nothing, refuses pictures that would fill the memory, prints no control characters, and
  the story can do nothing but what cards and clicks do.

* A file that another program holds is no damaged file. `paths.patiently` tries again for a second. If the settings, the
  balance, the retrained model or the looks of a shuffle still cannot be read, the app goes on with what it has, says so
  in the panel, and writes nothing over them.
* Without a log file the app starts all the same and says so. A sign that it is running (`running.lock`) that names no process
  counts for nothing once it is a minute old.
* One of our windows that lies over an area of the dealer's or mine is named in the panel, and so is one beside my area at
  a height where cards of other players have been seen (`CardSeen.place`). Only the first kind gives way by itself.

### Money and the report (integrator)

* `app/money.py` works out from the cards what every round came to, and lists the rounds as `PlayedRound`s: bet, result,
  edge and variance at the deal, and what the moves gave up.
* `reckoning.reckon(rounds, since=None) -> Report` adds them up: the result, what was to be expected, and the standard
  deviation after every round. Rounds without a known end are left out and counted, and so are moves that were not
  logged (`PlayedRound.unjudged`).
* `app/diary.py` keeps the rounds of every session in a file of its own and reads the earlier ones. Files are only
  touched on the thread for files.

## 4. Engine (A)

Public API, module-level functions of `blackjack_coach.engine`:

```python
advise(q: HandQuery, rules: Rules) -> Advice
next_round_edge(unseen: Counts, rules: Rules) -> EdgeEstimate      # method="exact"
next_card_odds(unseen: Counts, dealer_up: int | None, rules: Rules) -> tuple[float, ...]
suggest_bet(edge: EdgeEstimate, betting: BettingConfig) -> BetAdvice
warm_up(rules: Rules) -> None                                       # compile/load everything once
```

* **Exact, composition dependent.** Stand, hit, double and surrender EVs come from full recursion over the
  actual unseen cards, without replacement. No infinite-deck shortcuts, no sampling.
* **Peek.** With `dealer_peeks` and an ace/ten up, everything is conditional on no dealer blackjack. That
  also shifts the next-card odds: P(next = r | no blackjack) = P(r) · P(no blackjack | r drawn) / P(no
  blackjack). Without a peek, a dealer blackjack takes doubled and split bets too.
* **Surrender.** Late: given up after the peek; without a peek a dealer blackjack still takes the whole bet. Early:
  always half the bet, and while it is on offer (the first decision) every EV is for before the peek.
* **Split.** Each split hand is played by the best policy that sees only its own cards. With one split
  allowed the EV is exactly twice the EV of one such hand (the shoe is exchangeable). With resplits, handle
  the changing number of pair cards exactly or state and test the error bound. `verify/montecarlo.py`
  measures precisely this policy.
* **Insurance.** EV per unit staked = 3 · P(hole card is a ten) − 1. Only for a dealer ace on the first
  decision (two cards, not from a split).
* **Natural.** Two-card 21: only STAND, EV = the payout given no dealer blackjack.
* **Edge.** EV of the next round before any card is dealt: the average over all deals from `unseen` of the
  best play, including taking insurance when it is worth it.
* **Kelly.** stake = `kelly_fraction` × edge / variance × bankroll, capped by `max_bankroll_fraction` and
  `max_bet`, rounded *down* to `bet_step`. Edge ≤ 0: sit out (or `min_bet` if `can_sit_out` is false). If the
  result is below `min_bet`: suggest `min_bet` only if that is no more than the *full* Kelly stake and no more
  than `max_bankroll_fraction` of the bankroll, else sit out and say why. Never above the bankroll. Only a player who
  cannot sit out is told to bet a minimum above these limits.
* **Speed** (one core, after warm-up): `advise` under 150 ms for the slowest hand, `next_round_edge` under 1 s.

`engine/strategy.py`: total-dependent basic strategy derived from the engine for any `Rules`, plus Hi-Lo
index plays. For the default rules it must equal the published 4-8 deck S17 no-DAS chart.

`engine/simulate.py`, compiled, reproducible, CLI `python -m blackjack_coach.engine.simulate`:

* `flat`: basic strategy, one unit per round, real shoe with a cut card at the penetration ± 5 percentage
  points (uniform). Reports EV per round, 95% CI, rounds, seed.
* `counting`: Hi-Lo counter, index plays, stake from `suggest_bet`'s formula with the edge at the current
  true count. The edge-by-count table must come from the engine or from **separate** seeds, never from the
  reported run. Many independent bankroll paths. Three ways to handle bad counts: play every round; sit out
  below a true count of 0; sit out when the edge is not positive (what the app advises). While sitting out,
  the shoe is still dealt to the others. Reports for each: EV per round (money and units), 95% CI from
  independent paths, max drawdown (median, 95th percentile, worst), risk of ruin with its CI, average stake,
  share of rounds played.

Published reference values, 8 decks, S17, no DAS, resplit to four hands except aces
(<https://wizardofodds.com/games/blackjack/appendix/9/8ds17r4/>, `Rules(max_split_hands=4)`), overall
return **-0.005721**:

| Hand v dealer | Stand | Hit | Double | Split |
|---|---|---|---|---|
| 10,6 v A | -0.665364 | -0.516139 | -1.032278 | |
| 10,6 v 2 | -0.293417 | -0.470328 | -0.940656 | |
| 10,6 v 7 | -0.476193 | -0.410173 | -0.820345 | |
| 10,6 v 9 | -0.542666 | -0.505749 | -1.011497 | |
| 10,6 v 10 | -0.540827 | -0.535975 | -1.071950 | |
| 7,A v 2 | 0.123432 | 0.063193 | 0.120669 | |
| 7,A v 3 | 0.150405 | 0.090608 | 0.178901 | |
| 7,A v 9 | -0.182777 | -0.099039 | -0.286193 | |
| 7,A v 10 | -0.179245 | -0.143148 | -0.343788 | |
| 7,A v A | -0.100256 | -0.094736 | -0.362443 | |
| 6,5 v 6 | -0.151531 | 0.339415 | 0.678829 | |
| 6,5 v 10 | -0.541554 | 0.118798 | 0.178769 | |
| 6,5 v A | -0.663164 | 0.146433 | 0.124504 | |
| 6,4 v 9 | -0.543319 | 0.116689 | 0.146896 | |
| 5,4 v 3 | -0.247244 | 0.106154 | 0.130210 | |
| 10,2 v 4 | -0.211100 | -0.211161 | -0.422322 | |
| 6,A v 2 | -0.150456 | 0.000394 | -0.004736 | |
| 8,8 v A | -0.664189 | -0.514455 | -1.028909 | -0.366507 |
| 8,8 v 2 | -0.290732 | -0.469110 | -0.938221 | 0.005356 |
| 8,8 v 7 | -0.478988 | -0.410029 | -0.820058 | 0.264576 |
| 8,8 v 10 | -0.537752 | -0.536485 | -1.072970 | -0.487742 |
| A,A v 6 | -0.147712 | 0.187459 | 0.187954 | 0.678612 |
| A,A v 10 | -0.539205 | -0.067249 | -0.508503 | 0.181408 |
| 9,9 v 7 | 0.399563 | -0.588176 | -1.176352 | 0.334482 |
| 9,9 v 9 | -0.184712 | -0.613927 | -1.227853 | -0.092854 |
| 2,2 v 4 | -0.208518 | -0.047417 | -0.417037 | -0.038071 |
| 7,7 v 2 | -0.290011 | -0.367475 | -0.734950 | -0.198732 |
| 6,6 v 3 | -0.247638 | -0.232403 | -0.464807 | -0.200527 |
| 3,3 v 7 | -0.474314 | -0.153324 | -0.891195 | -0.108462 |

A second source gives -0.57% for the same rules and -0.04% for "no resplits":
<https://www.lasvegasadvisor.com/gambling-with-an-edge/the-house-edge-at-blackjack/>.

## 5. Vision (B)

Public API of `blackjack_coach.vision`:

```python
ScreenGrabber().grab(region: Rect) -> np.ndarray            # BGR uint8, use from one thread
TableWatcher(calibration, vision: VisionConfig, model: RankModel | None = None)
    .process(frame: np.ndarray, t: float, covered=()) -> list[TableEvent]
                                 # causal order; [] when nothing happened. covered: places under our own windows
    .table: TableMemory          # what the table looks like
    .last_observation: FrameObservation | None
    .set_model(model)            # swap after retraining
    .teach_shuffle(t)            # the user says "a shuffle is happening / just happened": learn its look
    .reset()                     # forget the table
TableMemory()                    # knows the table by its print, its colours and the cards that lie on it
    .remember(table, cards, t, covered)       # what it looks like now
    .in_place(table, covered) -> bool         # is it still at its place, at least for the most part?
    .find(wider_picture, was, covered) -> (x, y) | None       # where it is now
    .laid_over(table, covered, cards) -> Callable[[Rect], bool]
                                 # does something else lie at this place, apart from the cards seen now?
    .forget()
load_rank_model(path: Path | None = None) -> RankModel      # None: newest retrained model, else built-in
train.train_rank_model(patches, labels, *, sample_weight=None, seed=0) -> RankModel
train.load_base_patches() -> tuple[np.ndarray, np.ndarray]  # shipped training set: patches, label strings
train.save_rank_model(model, path)                          # plain .npz weights, no pickle
```

**Recognition.** Classic image processing finds light card faces and the rank symbol in each card's top-left
corner; a small classifier reads it (13 ranks plus "junk"). Inference is plain numpy from an `.npz`.
Confidence must be calibrated, because it decides when the user is asked. It has to cope with overlapping
fans, several hands, two- and four-colour decks, different card sizes, face-down cards, a mouse pointer or
chip over a card, and digits that are not cards (chips, totals, bets, banners).

Each picture gets two looks. The first knows nothing of the table (`corners.py`, `symbols.py`, `recogniser.py`).
Cards that it reads beyond doubt show how the ranks of this table are printed, and the second look searches for more
of the same print (`familiar.py`), but only where something shows around the corner. Where the next card cuts off a
symbol that looks like no rank, it is tried as a 10 whose 0 is partly covered (`tens.py`). `CardReader` (`reader.py`)
lets both looks work on pictures of any size: a high one is read in a copy that is a whole number of times smaller,
never lower than 720 pixels and never so small that ranks have fewer than 11.

Only what has changed is searched. `sheets.py` takes each picture apart into its pieces of paper, each with four blocks
of 4 pixels of the table around it. A piece that looks the same as in the picture before is the same object, and what
was found on it is kept: by the upright search, by the two searches of the turned picture for cards on their side, and
by the search for corners of the second look. The turned picture is searched only where paper with blank space is left
beside the upright cards, no farther from my box than the height of a card.

**Tracking.** A physical card produces exactly one `CardSeen`. It must hold through: slide-in and flip
animations, hands that re-centre when a card is added, pairs that separate, brief occlusion, flicker,
dropped frames, a mid-round redraw, tables cleared hand by hand or card by card, a misread that later corrects
itself, and tables without any animation, where a hand is laid out anew from one picture to the next.
`NewRound` when the table clears or is replaced by a fresh deal, and `RoundGoesOn` if its cards turn up again after all. A
card keeps its number for as long as the table is watched, also when it changes its seat: then it is taken back and
reported again under the same number. Pure logic, testable without pixels. When a new deal
brings the same ranks to the same places from one picture to the next, the suits tell the two apart (`suits.py`: no
names of suits, only whether two of them can be the same). Cards of equal rank may have been taken for one another, so
they are judged together: do the suits of the known ones go with as many places as seem to be theirs? Cards on their way
off the table are followed from where they lay. None of them is a new one, and neither is a stranger beside three times
as many of them. What has turned up where only another player's card can lie is not one of mine that has gone there.

**When the table cannot be seen.** The simulator's window can be moved, dragged or minimised, and other windows can
lie over it. What is seen at the chosen place then is not the table, so nothing may be concluded from it. Before a
picture reaches the `TableWatcher`, `app/eyes.py` asks its `TableMemory` whether it shows the table at its place. If
not, it is searched for in a wider picture. If it is found, the app follows it, and the round goes on. If it is not,
the panel says that the table is out of sight, and nothing changes until it is back.

`TableMemory` compares up to 300 details in each of 24 parts of the table. A detail of the print counts only where the
colour around it is right as well. If the table is darkened for a message, all its colours have to be darker by the same
factor; if it gets brighter that way when a start page goes away, a fifth of the print is enough. With another felt, or
when a dark table stays dark, its look is learned anew if the outlines of its print are still there, or if cards lie on
it and it ends where it always has. When half of the print goes from one picture to the next, the cards decide: two of
mine that are at least half of them have to be there, or it is another game.

In the meantime all screens are searched, at once and then after 2, 3, 5, 8 and every 10 seconds (`finder.py`). Small
patches of print that can be told at any size (SIFT) are compared with those of the table, and every square of 128
pixels gives up to 60 of them. What is found has to have the shape of the table, at 0.4 to 2.6 times its size and not
turned. And either three patches or more fit in each of four parts, spread over at least half of its width and height,
or most parts of the table that have print on them look right there. But no more than 16% of the print may be missing
where the bare table can be seen. A search takes one to two seconds on the
recognising thread, and a third of that if most of the screen has stayed as it was. The pictures are thrown away after
it. A table found elsewhere or in another size is looked at afresh: new calibration, new watcher, a first look, and the
session sorts out which cards it knows. A table with other print but the same colours is believed to be the same one
only when the known one is nowhere else. One with other colours is not, even with a round on it: the panel says that
another table lies there, and nothing is counted until the user chooses it or the known one is back. Only a table that
is known from another day and has not been seen since the start gives way to it. `TableLook` is the picture of the table
as far as it has been seen without cards. The app keeps it in `table.png` in its data folder, written at most once a
minute, and starts with it the next day. Then nothing else is taken for the table. It is deleted when another table is
chosen.

A card under something that lies
on the table stays where it was (`laid_over`), and a table that is cleared while cards are hidden is not taken for the
end of the round. While the table is darkened for a message and no card of mine or of the dealer can be read, the cards count as hidden.
A look at the table's place, taken while it is out of sight, that shows some of the known cards where
they were, but not all of them, is the same table partly covered. It is not taken for another one. What a card has
hidden since the watching began is learned only when the bare table around it looks as it was learned, so that a
window over it is not taken for a part of the table. All windows of the app itself, dialogs and menus too, are left out of the picture (`covered`), and
a card under one of them counts as hidden even where the table is not known. Anything else must be larger than a card
to count as lying over one, because a card that lies face down where one of the last round lay is no cover.

**Totals.** What the table prints beside a hand is a second opinion on its cards (`numbers.py` reads numbers, `printed.py`
finds out which of them are totals, `totals.py` compares). A place, measured from the upper or the lower edge of the hand in
heights of a card, is trusted after right numbers for four hands with three different totals. A total that leaves only one
good explanation, 95% likely or more by the chances that the recogniser gave, relabels cards (`CardRelabelled` with `total`
set); cards that the user has typed, corrected or confirmed are never changed. Then comes `HandTotal`, once for each new
total of a hand, whether it fits or not. At most one place is read in each picture, and only beside hands that have been
at rest for 0.4 s.

**Shuffles.** The point varies, so detect it. Layers: (1) shuffle text on the table ("SHUFFLING", "Shuffling
the shoe...", "New shoe" in any common font; `words.py` reads it, `shuffles.py` watches for it), (2) a look
the user has taught with `teach_shuffle`, saved in `paths.shuffle_cues_dir()`, (3) the session's sanity check.
One banner gives one event. Unsure: set `needs_confirmation`.

**Seeds.** Training uses seeds below 1,000,000, tuning 1,000,000-1,999,999, reported tests 2,000,000 and up.
Some fonts and layouts are held out of training completely, and the accuracy on them is reported separately.

**Mock table**, `python -m blackjack_coach.vision.mock_table`: a real window with a real 8-deck game, drawn with
QPainter (suits as vector paths). Options:

| Option | Meaning |
|---|---|
| `--seed N` | decides cards, look and timing |
| `--theme NAME` | a named look, or `random` |
| `--seats N` | other players, 0-3 |
| `--decks`, `--penetration`, `--penetration-jitter` | defaults 8, 0.5, 0.05 |
| `--shoes N`, `--rounds N` | stop and exit after that many (0: no limit) |
| `--speed X` | 1.0 deals a card about every 0.6 s; larger is faster |
| `--autoplay` / `--no-autoplay` | plays basic strategy by itself, or shows Deal/Hit/Stand/Double/Split buttons |
| `--decision-delay S` | thinking time of the automatic player before each move |
| `--animation` / `--no-animation` | cards slide and turn over, or every picture simply shows the next state |
| `--start-after S` | an empty table for so long, to choose it before the first card |
| `--pos X,Y`, `--size W,H` | window placement |
| `--times X` | the same table on a high-resolution screen: the window and all that is in it are so many times larger |
| `--truth FILE` | ground truth as JSON lines, flushed at once |

Truth lines all have `"mono"` (`time.monotonic()` of the first paint that shows it, at its final place) and
`"type"`:

```
{"type":"window","x":0,"y":0,"w":1100,"h":720,"dealer_zone":[l,t,r,b],"player_zone":[l,t,r,b], ...}
{"type":"card","seq":1,"label":"Q","suit":"h","zone":"player","hand":0,"shoe":1,"round":3}
{"type":"hole","shoe":1,"round":3}                  a face-down card was placed; its "card" line follows when revealed
{"type":"split","shoe":1,"round":3}
{"type":"decision","hand":0,"cards":["Q","6"],"dealer":"10","action":"hit","shoe":1,"round":3}   before the move is made
{"type":"round_end","shoe":1,"round":3,"units":[2.0],"doubled":[true],"turned":[false]}
                                                    table cleared; per hand of mine, from the left: what it won or
                                                    lost in bets of one hand, whether it was doubled, and whether
                                                    one of its cards was laid on its side
{"type":"shuffle","shoe":1}                         banner shown; shoe 1 is finished
{"type":"input","what":"MouseButtonPress"}          the table received a click or a key
{"type":"exit"}
```

`x, y, w, h` are screen pixels of the drawn table (what `mss` grabs); the zones are fractions of it.

The same scene can be rendered to an image at a virtual time, without a window, so that whole shoes can be
replayed quickly and repeatably. CLIs that print their numbers and exit non-zero on failure:
`python -m blackjack_coach.vision.evaluate` (accuracy on unseen frames) and
`python -m blackjack_coach.vision.replay` (whole shoes, zero missed or doubled cards).

**Speed,** on one core: a 1100×720 picture in which something changed takes about 50 ms (30 to 66, depending on the
table), one in ten takes 75 to 150 ms, and the longest 0.3 s. One of 3300×2160 takes about 90 ms, one in ten 0.2 s, and
the longest 0.7 s. A picture in which nothing moved takes 3 to 12 ms. (The first plan was 40 ms. The second look takes
the rest, and it is worth it: what counts is that advice is there within a second of the card.)

## 6. Panel and pad (C)

Public API of `blackjack_coach.ui`:

```python
SidePanel(QWidget):   render(state: PanelState); command = Signal(object); painted = Signal(int, float); moved = Signal(int, int)
ManualPad(QWidget):   render(state: PanelState); command = Signal(object); moved = Signal(int, int)
ReportWindow(QWidget): render(state: ReportState)                            # was it skill or luck?
ReviewWindow(QWidget): render(state: ReviewState); command = Signal(object)  # the costliest mistakes, and a practice
calibrate(parent=None) -> Calibration | None      # full-screen region selector, returns when done or cancelled
SettingsDialog(config: AppConfig, parent=None).result_config() -> AppConfig | None
GlobalHotkeys(command_sink).start() / .stop()     # optional, needs pynput, listens only
apply_theme(app: QApplication)
```

* **Panel:** about 300 px wide, always on top, never takes the keyboard from the simulator when it updates.
  Most important first: best action in large type with its EV; EV of every legal option; insurance when it
  applies; next-card odds for A to 10; bust chance; dealer bust chance; running and true count, cards left;
  edge on the next round and the suggested bet, or "Sit out". Cards of this round are shown and can be
  clicked to correct them. For split hands every hand's advice is visible and the active one stands out.
* **Missed cards:** every row (dealer, each of my hands, others) ends in a **+** that opens a picker with a key
  for every value; it stays open, the number keys add to the same place, **Take back** removes the last one and
  **Off table** only counts. **Last round** shows the finished rounds of the shoe, where cards can be added,
  changed and removed; the count, the balance and the next bet are worked out again, and the logged decisions of
  that round are replaced if they turn out otherwise. Where the cards leave two moves open (stand or surrender,
  hit or double), the view says which one was counted and has a key for the other (`SayMove`). A card added by hand to my hand or the dealer's and then seen in the same place counts once, and the
  panel asks; among the other players both count until the user says they are one. A new shoe closes the picker.
* **Question:** shown inside the panel, never as a pop-up that steals focus: the picture, the best guesses
  as one-click buttons, all ranks, "not a card". The same place asks "Did the shoe just shuffle?", "Is it still
  the same round?", "The card you added?" and, if a printed total does not fit, "Was a 5 missed?" with a key that puts it
  right and **Leave it**.
* **Small panel** (`AppCommand.COMPACT`, kept in the settings, `PanelState.compact`): 300 x 238 pixels instead of 300 x
  692. The call with its EV, and below it the count, the edge, the next bet, the balance and the last round. What needs
  the user takes the place of these figures: the keys of test me, or a question. Of the two, the keys go first unless
  the question is about a card on which the move hangs. Insurance is said in the line of the call. Each size has its own
  place on the screen (`ui.panel_pos`, `ui.compact_pos`).
* **Spoken move** (`app/voice.py`, `AppCommand.VOICE`, kept in the settings, `PanelState.voice`): plays recordings that
  come with the app, with `winsound` on a thread of its own. `None` where there is no such player, and then the menu
  does not offer it. It follows the same snapshots as the panel and says the call of the hand being played once, and
  again only if the move changes. Something new replaces whatever has not been said yet.
* **Out of the way** (`app/aside.py`): after the table has been chosen, every visible window of ours goes to the nearest
  place on its screen that covers the least: of the dealer's and my area first, then of our other windows, then of the
  rest of the table. Later a window only moves if it covers a card area or another window of ours, and only when the
  watching starts, the table has moved, or the window has just been opened or unfolded. Never because the user has
  dragged it somewhere. That is for now (`ToolWindow.give_way`): `own_place` stays what it was, is the one that is saved,
  and the window goes back there when it can.
* **Pad:** compact, sits in a corner. Rank buttons A to 10, target Player/Dealer/Other, Undo, New round,
  Shuffle. A thin row reports what I did (Hit, Stand, Double, Split, plus Surrender when the rules have it);
  Split also separates the pair and "Next hand" moves between split hands. Once the dealer can take no more
  cards, the next card typed starts a new round without **New round**; Player or Dealer chosen after that is for
  one forgotten card of the finished round.
* **Hotkeys while pad or panel has the keyboard:** `A`/`1` ace, `2`-`9`, `0`/`T`/`J`/`Q`/`K` ten; `P`/`D`/`O` target;
  `U` or `Backspace` undo; `N` or `Enter` new round; `S` shuffle; `F1` hit, `F2` stand, `F3` double, `F4` split, `F5`
  surrender, `F6` insurance taken; `Tab` next hand. Global hotkeys (off by default) are the same keys with `Ctrl+Alt`.
* **Test me** (`AppCommand.TEST_ME`, kept in the settings): a hand with `hidden` set shows "Your move?" and a key for
  every legal move in the place of the values; `AnswerMove` says what the user would do. `HandView.guess` then holds the
  answer against the best move, and `PanelState.score` counts first answers. The first `ReportAction` about a hand is an
  answer, too. Only the best move, or one that is as good, counts as done with it. `Undo` takes the last answer back
  before anything that happened earlier. Within the time of a double click after an answer, no `AnswerMove` or
  `ReportAction` counts.
* **Split hands:** the small move beside each hand is a key (`PickHand`) that goes to that hand, unless it is over. In test
  me it is a **?** as long as the hand has not been answered. `NextHand` goes to finished hands as well.
* **Report:** opened from the menu. `ReportState` holds this session, the earlier ones and all of them together as
  `Report`s. Which of them, and whether chart or table, is the window's own affair.
* **Review:** opened from the menu. `ReviewState` holds a `Review` of this session and one of everything that is logged:
  how many moves were best, what was given up, the five costliest habits and the five costliest moves. The practice asks
  these hands again and is the window's own affair, too. Its only command is `ForgetDecisions`, for a round whose cards
  were read wrong. A new state does not disturb a practice that is going on.
* **Region selector:** each monitor is shown as a frozen screenshot taken with `mss`, the user drags the table,
  then the dealer area, then their own area (sensible boxes are pre-drawn, Enter accepts). Coordinates come
  from image pixels scaled to the monitor's `mss` size, so display scaling cannot shift them.
* The UI holds no game state: everything it shows is in `PanelState`, everything it does is a command.
* `painted(version, monotonic_time)` fires after the first paint that shows that version; the one-second
  latency check relies on it.
* Colour is never the only signal; text contrast is at least 4.5:1; everything works by keyboard.

## 7. Learning (D)

Public API of `blackjack_coach.learning`:

```python
CorrectionStore(folder): .add(patch, label, predicted, confidence, kind) ; .load() -> (patches, labels) ; len()
retrain(corrections: Path, models: Path, *, seed=0) -> RetrainReport       # runs in a worker process
DecisionLog(path): .record(DecisionRecord) ; .forget(t, shoe, round) ; .summary() -> DecisionSummary ; .worst(n) ; .leaks(n)
                   .review(n=5, *, mine=False) -> Review     # mine: only what was recorded through this object
                   .export_csv(path) ; .close()
train_challenger(rules, folder, *, shoes, seed, workers) -> Path
evaluate_challenger(folder, rules, *, shoes, seed, workers) -> GateReport   # writes the verdict next to the model
load_advisor(folder, rules) -> StrategyEngine | None     # the challenger, only if its gate passed for these rules
```

* **Corrections** are pictures of the rank symbol with the label the user gave ("junk" for "not a card").
  Retraining combines them with the shipped set and installs the new recogniser only if it is no worse on a
  held-out part of the shipped set and better on held-out corrections. The old model is kept.
* **Decision log:** SQLite, written on its own thread. Every decision with all EVs, the chosen move, whether
  that was reported or inferred, and the EV loss.
* **Challenger:** a scikit-learn model that maps a hand and the shoe composition to the EV of each action. It
  learns from engine EVs or from averages of very many independent rollouts, never from single results.
* **Gate:** on shoes never used in training. Where challenger and engine choose differently, both choices are
  valued with `verify/montecarlo.py`, not with the engine's own opinion. The challenger is used only if the
  95% lower bound of its average gain per decision is above zero. Otherwise the maths engine stays. Either
  verdict is a valid result and is reported as it is.

## 8. Quality bar

Everything below is demonstrated with real command output. `python -m blackjack_coach.verify.checklist run` runs it
all and keeps the output in `evidence/`, `... checklist show` sums it up (see README, "Check it yourself"):

| # | Claim | Check |
|---|---|---|
| 1 | Full test suite exits 0 | `pytest` |
| 2 | Engine EVs match an independent Monte Carlo on 20+ varied hands | `verify.ev_check` |
| 3 | Flat basic strategy, 10M+ rounds, within 0.1 points of a cited edge | `verify.house_edge` |
| 4 | Counting, 10M+ rounds: EV, CI, drawdown, ruin, both ways of handling bad counts | `engine.simulate counting` |
| 5 | ≥ 99% on unseen frames; full-shoe replay with zero missed or doubled cards | `vision.evaluate`, `vision.replay` |
| 6 | Advice within 1 s of a card on the mock table | `verify.end_to_end --mode screen` |
| 7 | End-to-end run in screen and manual mode | `verify.end_to_end` |
| 8 | Fresh reviewer has no open critical bugs | review report |
| 9 | README works for a beginner | README.md, clean-install test |

The moved, minimised, covered and zoomed window has a check of its own, `verify.moved_window`, which also looks for a
table that is known from another day. So have simulators that stutter or draw their animation in few steps,
`verify.moving_cards`. Both play half of their games at a copy of blackjacktrainer.fyi, and compare not only the count but
also what everybody has with what lies there (`verify/whose.py`). They were not asked for, so they are listed with a +
and do not count.

On check 2: each comparison has a 5% chance of missing its own 95% interval even if the engine is perfect. All
hands are fixed in advance and all are printed; the check needs at least 20 hands inside their individual
intervals **and** a miss rate consistent with 5% **and** every hand inside the simultaneous 95% interval.

## 9. Library notes (checked 24 December 2026)

Installed: Python 3.13, numpy 2.5.5, numba 0.68.1, OpenCV 5.1.0 (headless), PySide6 6.12.1, mss 10.2.0,
scikit-learn 1.10.0, pytest 9.2, pytest-qt 4.5.

* **mss 10.2:** use `with mss.MSS() as sct`; `mss.mss()` is deprecated. `grab({"left","top","width","height"})`,
  `.bgra`. `monitors[0]` is all screens together.
* **OpenCV 5:** the wheel has no `cv2.ml` and no `cv2.HOGDescriptor`. `findContours` returns two values. Stay
  within calls that also exist in 4.10, because older macOS versions get a 4.x wheel.
* **PySide6:** `QShortcut` and `QAction` live in `QtGui`. Only `PySide6-Essentials` is installed.
* **numba 0.68:** needs numpy < 2.6. No wheels for Intel Macs. Set nothing yourself: `NUMBA_CACHE_DIR` is set in
  `blackjack_coach/__init__.py`. Compile with `cache=True`.
* **scikit-learn 1.10** and **numpy 2.5** need Python 3.12 or newer, hence `requires-python >= 3.12`.
* Context7 is out of quota here. For anything not listed, read the installed package or its official docs.

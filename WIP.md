# Work in progress, paused on 25 December 2026

This branch holds unfinished repairs of what the third independent review of `f50c3ec` (`main`) found: 3 critical and
5 minor findings. **It is not verified as a whole.** Delete this file before the branch goes into `main`.

## Done on this branch

| Finding | State |
|---|---|
| Critical: cards under another window were counted twice | Repaired in `vision/tracker.py`, `vision/memory.py`, `vision/watcher.py`. In simulation 0 extra cards in 1,482 windows over a waiting hand (12 in 632 before). With the game going on under the window: 3 extra and 254 missed of 12,145 cards. Measured before the last change of `memory.py` and `watcher.py`. |
| Critical: a simulator that was gone for a moment and came back beside its old place was not followed | Repaired in `app/eyes.py` (`_Looker._is_over`: the search in vain must be younger than the cards). The table that failed (seed 10090003: 34 dealt, 66 counted) is right now. |
| Critical: whatever lay at the remembered place at the start was taken for the table | Repaired in `app/eyes.py`, `app/coach.py` (`just_chosen`) and `vision/memory.py` (`_wrong_places`). Six of the reviewer's scenarios were run in the real app. The five whose output was complete were right. The last one (seed 10050003) ran out of its time limit, so it says nothing yet. |
| Minor 1: the window check passed although a count was wrong in between | Repaired in `verify/moved_window.py`, with three new kinds of mishaps. "another window over it at first": 6 of 6 tables right. The others were tried on 2 tables each. |

## Tests

* `tests/vision/test_tracker.py`: 304 passed, before the last changes of `memory.py`.
* `tests/vision/test_memory.py`: 127 passed, and the 5 new ones passed.
* `tests/app/test_eyes.py`: 34 passed. Afterwards the last test was rewritten (`reads_them`) and has not been run.
* `tests/app/test_coach.py`: changed for `just_chosen`, not run yet.
* `tests/verify/test_moved_window.py`: not run since the check was changed.
* The full suite has not been run on this branch. On `main` it passed: 2,939 tests.

## Where to go on

1. Run the four test files above, then `tests/vision/test_watcher.py` and `test_shuffles.py`.
2. Check that the new tests in `test_eyes.py` fail with the code of `main`.
3. Run the rest of the reviewer's scripts and repeat the tracker simulations.
4. Minor findings still open: say in README which share of the 3,840 pictures had new fonts and layouts, with its
   number; numbers without a source in DECISIONS.md, and a check for "1 of 30 / 1 of 200" in README
   (`verify/look_again.py`); document that the end of a round under a message is noticed with the next card; refuse a
   tiny `bet_step` in `BettingConfig`.
5. Look into practice shoe 1972409: a Q read as a 6, one round joined with the next, 5 cards missed.
6. Window check and whole practice shoes on fresh tuning seeds (from 1,972,530), then SPEC, DECISIONS and README.
7. Full test suite, merge into `main`, then a fourth independent reviewer (seeds from 11,000,000).
8. Sixth official recognition check (4,500,000 and 4,700,000), only when the vision code is final.
9. All checks once more with `python -m blackjack_coach.verify.checklist run`, then the final PASS/FAIL table.

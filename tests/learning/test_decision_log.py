"""The decision log: nothing gets lost, nothing blocks the window, and it never says who won."""

import csv
import dataclasses
import logging
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import closing
from datetime import datetime

import pytest

from blackjack_coach.interfaces import Action, DecisionRecord, Review, full_shoe, remove_cards
from blackjack_coach.learning import decision_log
from blackjack_coach.learning.decision_log import DecisionLog

S, H, D, P, INS = Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT, Action.INSURANCE


def decision(cards=(10, 6), up=10, *, chosen=S, evs=None, chosen_from="reported", **kw):
    evs = evs or {S: -0.54, H: -0.53}
    best = max(evs, key=evs.get)
    known = {
        "t": 1_766_567_890.25,
        "shoe": 2,
        "round": 17,
        "hand": 0,
        "cards": cards,
        "dealer_up": up,
        "unseen": remove_cards(full_shoe(8), (*cards, up)),
        "evs": evs,
        "best": best,
        "chosen": chosen,
        "ev_loss": evs[best] - evs[chosen],
        "chosen_from": chosen_from,
        "true_count": -1.25,
        "rules": {"decks": 8, "surrender": "none"},
    }
    return DecisionRecord(**{**known, **kw})


def costing(loss, **kw):
    """A decision that gave up ``loss``."""
    return decision(evs={S: -0.5, H: -0.5 - loss}, chosen=H, **kw)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "decisions.sqlite"


@pytest.fixture
def log(path):
    log = DecisionLog(path)
    yield log
    log.close()


def rows(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]


class TestWhatItKnows:
    def test_a_decision_comes_back_complete(self, log):
        original = decision(
            (8, 8), 6, chosen=H, evs={S: -0.2, H: -0.1, D: -0.9, P: 0.3}, from_split=True, hands_in_play=2,
            advice_source="challenger", hand=1,
        )  # fmt: skip
        log.record(original)
        [back] = log.worst(1)
        assert back == original
        assert all(isinstance(a, Action) for a in back.evs)

    def test_summary(self, log):
        for item in (
            costing(0.10),
            costing(0.02, chosen_from="inferred"),
            decision(chosen=H),  # the best move
            decision(chosen=H, chosen_from="inferred"),
        ):
            log.record(item)
        got = log.summary()
        assert got.decisions == 4
        assert got.ev_lost == pytest.approx(0.12)
        assert got.ev_lost_per_decision == pytest.approx(0.03)
        assert got.best_share == 0.5
        assert (got.reported.decisions, got.inferred.decisions) == (2, 2)
        assert (got.reported.ev_lost, got.inferred.ev_lost) == pytest.approx((0.10, 0.02))
        assert (got.reported.best_share, got.inferred.best_share) == (0.5, 0.5)

    def test_an_equally_good_move_is_a_best_move(self, log):
        log.record(decision(evs={S: -0.5, H: -0.5}, best=S, chosen=H))
        assert log.summary().best_share == 1.0

    def test_an_empty_log(self, log):
        got = log.summary()
        assert (got.decisions, got.ev_lost, got.ev_lost_per_decision, got.best_share) == (0, 0.0, 0.0, 0.0)
        assert log.worst(5) == []
        assert log.leaks(5) == []

    def test_worst_lists_the_most_expensive_first_and_no_free_ones(self, log):
        for loss in (0.05, 0.30, 0.0, 0.10):
            log.record(costing(loss))
        assert [r.ev_loss for r in log.worst(10)] == pytest.approx([0.30, 0.10, 0.05])
        assert [r.ev_loss for r in log.worst(2)] == pytest.approx([0.30, 0.10])

    def test_leaks_add_up_small_mistakes_made_often(self, log):
        """One blunder costs less than a habit."""
        log.record(costing(0.25, cards=(10, 2), up=4))
        for cards in ((10, 6), (6, 10), (9, 7), (5, 5, 6), (10, 5, 1)):
            log.record(costing(0.06, cards=cards, up=10))
        log.record(costing(0.06, cards=(10, 6), up=9))  # another dealer card is another situation
        got = [(k.hand, k.dealer_up, k.chosen, k.best, k.times, round(k.ev_lost, 6)) for k in log.leaks(10)]
        assert got == [
            ("hard 16", 10, H, S, 5, 0.30),
            ("hard 12", 4, H, S, 1, 0.25),
            ("hard 16", 9, H, S, 1, 0.06),
        ]
        assert len(log.leaks(2)) == 2

    def test_leaks_put_cost_before_frequency(self, log):
        """And one blunder can cost more than a habit."""
        for _ in range(5):
            log.record(costing(0.01, cards=(10, 6)))
        log.record(costing(0.40, cards=(10, 2)))
        assert [(k.hand, k.times) for k in log.leaks(10)] == [("hard 12", 1), ("hard 16", 5)]

    def test_leaks_tell_apart_what_was_done_and_what_was_right(self, log):
        evs = {S: 0.0, H: 0.1, D: 0.2}
        log.record(decision((6, 5), 6, chosen=S, evs=evs))
        log.record(decision((6, 5), 6, chosen=H, evs=evs))
        log.record(decision((6, 5), 6, chosen=H, evs={S: 0.3, H: 0.0}))
        assert {(k.chosen, k.best) for k in log.leaks(10)} == {(S, D), (H, D), (H, S)}

    @pytest.mark.parametrize(
        ("cards", "name"),
        [
            ((10, 6), "hard 16"),
            ((1, 7), "soft 18"),
            ((1, 7, 10), "hard 18"),
            ((8, 8), "pair of 8s"),
            ((1, 1), "pair of aces"),
            ((10, 10), "pair of tens"),
            ((4, 4, 4), "hard 12"),
        ],
    )
    def test_situations_are_named_as_players_name_them(self, log, cards, name):
        log.record(costing(0.1, cards=cards))
        assert log.leaks(1)[0].hand == name

    def test_insurance_is_a_situation_of_its_own(self, log):
        log.record(decision((10, 6), 1, chosen=INS, evs={INS: -0.04, S: 0.0}))
        [leak] = log.leaks(5)
        assert (leak.hand, leak.dealer_up, leak.chosen, leak.best) == ("insurance", 1, INS, S)

    def test_csv_export(self, log, tmp_path):
        log.record(costing(0.25))
        log.record(decision((1, 7), 9, chosen=H, evs={S: -0.18, H: -0.1}, chosen_from="inferred"))
        target = tmp_path / "decisions.csv"
        log.export_csv(target)
        with open(target, newline="", encoding="utf-8") as f:
            first, second = csv.DictReader(f)
        assert (first["cards"], first["dealer_up"], first["chosen"], first["best"]) == (
            "10,6", "10", "hit", "stand",
        )  # fmt: skip
        assert float(first["ev_loss"]) == pytest.approx(0.25)
        assert (float(second["ev_hit"]), second["ev_double"], second["chosen_from"]) == (-0.1, "", "inferred")
        assert first["time"].startswith("2025-12-24T")
        assert sorted(p.name for p in tmp_path.glob("*.csv*")) == ["decisions.csv"]


class TestReview:
    """What the window "Review my mistakes" asks for, in one go."""

    def test_the_totals_the_habits_and_the_worst_hands(self, log):
        for cards in ((10, 6), (9, 7)):
            log.record(costing(0.06, cards=cards, up=10))
        log.record(costing(0.25, cards=(10, 2), up=4))
        log.record(decision(chosen=H))
        got = log.review(n=5)
        assert (got.decisions, got.best, got.ev_lost) == (4, 1, pytest.approx(0.37))
        assert got.habits == tuple(log.leaks(5)) and [k.times for k in got.habits] == [1, 2]
        assert got.worst == tuple(log.worst(5)) and got.worst[0].cards == (10, 2)

    def test_it_lists_no_more_than_asked_for(self, log):
        for total in range(2, 9):
            log.record(costing(0.1, cards=(10, total)))
        got = log.review(n=3)
        assert (len(got.habits), len(got.worst), got.decisions) == (3, 3, 7)

    def test_only_what_was_recorded_here(self, log, path):
        """Not by the clock, which can be set back, and a second copy of the app writes into the same file."""
        with closing(DecisionLog(path)) as other:
            other.record(costing(0.30, t=100.0, cards=(10, 2)))
            assert other.review(mine=True).decisions == 1
            log.record(costing(0.06, t=200.0))
            other.record(costing(0.40, t=300.0, cards=(10, 3)))
            assert other.review(mine=True).decisions == 2
            log.record(decision(t=50.0, chosen=H))
            got = log.review(mine=True)
            assert (got.decisions, got.best, got.ev_lost) == (2, 1, pytest.approx(0.06))
            assert [k.hand for k in got.habits] == ["hard 16"] and [d.t for d in got.worst] == [200.0]
            assert log.review().decisions == 4

    def test_what_was_taken_out_is_not_mixed_up_with_what_takes_its_place(self, log, path):
        with closing(DecisionLog(path)) as other:
            for one, another in ((log, other), (other, log)):
                one.record(costing(0.06, t=200.0))
                one.forget(200.0, 2, 17)
                assert one.review() == Review()
                another.record(costing(0.30, t=100.0))
                assert another.review(mine=True).decisions == 1
                assert one.review(mine=True) == Review()
                another.forget(100.0, 2, 17)
                assert another.review() == Review()

    def test_nothing_on_file(self, log):
        assert log.review() == Review()

    def test_a_habit_comes_with_the_time_it_cost_most(self, log):
        for cards, loss in (((10, 6), 0.05), ((9, 7), 0.11), ((6, 10), 0.02)):
            log.record(costing(loss, cards=cards, t=1000 * loss))
        dearest = costing(0.11, cards=(9, 7), t=110.0)
        [habit] = log.leaks(5)
        assert habit.example == dearest
        assert (habit.times, habit.ev_lost) == (3, pytest.approx(0.18))


class TestItNeverKnowsWhoWon:
    def test_no_column_for_a_result(self, log, path):
        log.record(decision())
        log.close()
        with closing(sqlite3.connect(path)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(decisions)")}
        assert columns >= {"cards", "dealer_up", "chosen", "best", "ev_loss"}
        forbidden = ("win", "won", "lost", "result", "outcome", "profit", "paid", "payout", "dealer_total")
        assert not [c for c in columns for word in forbidden if word in c]

    def test_only_decisions_can_be_recorded(self, log):
        for thing in (1.0, -1, "win", {"won": True}, None, dataclasses.asdict(decision())):
            with pytest.raises(TypeError):
                log.record(thing)
        assert log.summary().decisions == 0


class TestBadRecords:
    @pytest.mark.parametrize(
        "wrong",
        [
            {"ev_loss": -0.1},
            {"ev_loss": float("nan")},
            {"ev_loss": float("inf")},
            {"chosen_from": "guessed"},
            {"chosen": "stay"},
            {"t": float("nan")},
        ],
    )
    def test_nonsense_is_refused_and_does_not_hold_up_the_rest(self, log, wrong):
        log.record(costing(0.1))
        with pytest.raises(ValueError):
            log.record(dataclasses.replace(costing(0.1), **wrong))
        log.record(costing(0.2))
        assert log.summary().ev_lost == pytest.approx(0.3)


class TestThreads:
    def test_close_writes_everything_that_is_queued(self, path):
        log = DecisionLog(path)
        for n in range(3_000):
            log.record(decision(round=n))
        log.close()
        assert rows(path) == 3_000

    def test_closing_twice_is_fine_and_recording_afterwards_is_an_error(self, path):
        log = DecisionLog(path)
        log.close()
        log.close()
        with pytest.raises(ValueError, match="closed"):
            log.record(decision())
        with pytest.raises(ValueError, match="closed"):
            log.summary()

    def test_decisions_from_several_threads_all_arrive(self, log):
        def play(shoe):
            for n in range(200):
                log.record(decision(shoe=shoe, round=n))

        threads = [threading.Thread(target=play, args=(s,)) for s in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert log.summary().decisions == 1_000

    def test_two_logs_can_share_a_file(self, path):
        """The user may start the app twice."""
        first, second = DecisionLog(path), DecisionLog(path)
        for n in range(50):
            first.record(decision(round=n))
            second.record(decision(round=n))
        first.close()
        second.close()
        assert rows(path) == 100

    def test_two_copies_of_the_app_may_create_the_log_at_the_same_moment(self, path, monkeypatch, caplog):
        """Both find no log. The slower one has to go on with what the faster one has just made."""
        real_connect, overtaken = sqlite3.connect, []

        class Slow(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql == "BEGIN IMMEDIATE" and not overtaken:
                    overtaken.append(True)
                    make_empty_log(path)
                return super().execute(sql, *args)

        monkeypatch.setattr(
            decision_log.sqlite3, "connect", lambda *args, **kw: real_connect(*args, factory=Slow, **kw)
        )
        with closing(DecisionLog(path)) as log:
            assert log.summary().decisions == 0
            log.record(decision())
            assert log.summary().decisions == 1
        assert overtaken
        assert caplog.text == ""

    def test_the_log_continues_where_it_stopped(self, path):
        for _ in range(3):
            log = DecisionLog(path)
            log.record(costing(0.1))
            log.close()
        with closing(DecisionLog(path)) as log:
            assert log.summary().ev_lost == pytest.approx(0.3)


class TestARoundThatTurnedOutOtherwise:
    """The user can set a move right after the round was written down. Its records are then replaced."""

    def test_its_records_go(self, log, path):
        log.record(decision(t=100.0, round=1))
        log.record(decision(t=100.0, round=1, hand=1))
        log.record(decision(t=101.0, round=2))
        log.forget(100.0, shoe=2, round=1)
        assert log.summary().decisions == 1
        assert rows(path) == 1

    def test_those_of_an_earlier_start_of_the_app_stay(self, log):
        log.record(decision(t=50.0, round=1))  # shoes and rounds are counted anew at every start
        log.record(decision(t=100.0, round=1))
        log.forget(100.0, shoe=2, round=1)
        assert log.summary().decisions == 1

    def test_what_takes_their_place_stays(self, log, path):
        log.record(decision(t=100.0, round=1))
        log.forget(100.0, shoe=2, round=1)
        log.record(decision(t=200.0, round=1, chosen=H))
        assert log.summary().decisions == 1
        assert rows(path) == 1

    def test_records_that_still_wait_for_the_disk_are_never_written(self, path, impatient):
        make_empty_log(path)
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            log = DecisionLog(path)
            log.record(costing(0.1, t=100.0, round=1))
            wait_until(lambda: log.waiting[0] == 1)
            log.forget(100.0, shoe=2, round=1)
            wait_until(lambda: log.waiting == (0, 0.0))
            other.execute("COMMIT")
        log.close()
        assert rows(path) == 0

    def test_a_locked_file_does_not_lose_the_removal(self, path, impatient):
        log = DecisionLog(path)
        log.record(decision(t=100.0, round=1))
        assert log.summary().decisions == 1  # it is on file
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            log.forget(100.0, shoe=2, round=1)
            time.sleep(3 * decision_log.RETRY_S)
            other.execute("COMMIT")
        log.close()
        assert rows(path) == 0


@pytest.fixture
def impatient(monkeypatch):
    """Do not keep the test waiting as long as a user's disk deserves."""
    monkeypatch.setattr(decision_log, "RETRY_S", 0.05)
    monkeypatch.setattr(decision_log, "BUSY_S", 0.05)
    monkeypatch.setattr(decision_log, "CLOSE_PATIENCE_S", 0.3)


def wait_until(done, patience=5.0):
    end = time.monotonic() + patience
    while not done():
        assert time.monotonic() < end
        time.sleep(0.01)


def make_empty_log(path):
    with closing(DecisionLog(path)) as log:
        assert log.summary().decisions == 0


class TestTrouble:
    def test_a_locked_file_delays_nothing_and_loses_nothing(self, path, impatient, caplog):
        make_empty_log(path)
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            log = DecisionLog(path)
            start = time.perf_counter()
            for n in range(500):
                log.record(costing(0.1, round=n))
            assert time.perf_counter() - start < 0.5
            time.sleep(0.3)
            assert other.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
            other.execute("COMMIT")
        log.close()
        assert rows(path) == 500
        assert caplog.text.count("trying again") == 1  # said once, not every time

    def test_reading_works_while_someone_else_writes(self, path, impatient):
        with closing(DecisionLog(path)) as log:
            log.record(costing(0.1))
            assert log.summary().decisions == 1
            with closing(sqlite3.connect(path, isolation_level=None)) as other:
                other.execute("BEGIN IMMEDIATE")
                assert log.summary().decisions == 1

    def test_what_waits_to_be_written_is_known(self, path, impatient):
        make_empty_log(path)
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            log = DecisionLog(path)
            for n in range(3):
                log.record(costing(0.1, round=n))
            wait_until(lambda: log.waiting[0] == 3)
            assert log.waiting[1] == pytest.approx(0.3)
            other.execute("COMMIT")
        wait_until(lambda: log.waiting == (0, 0.0))
        log.close()
        assert rows(path) == 3

    def test_a_file_that_stays_locked_does_not_keep_the_app_from_closing(self, path, impatient, caplog):
        make_empty_log(path)
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            log = DecisionLog(path)
            for n in range(20):
                log.record(costing(0.1, round=n))
            start = time.perf_counter()
            log.close()
            assert time.perf_counter() - start < 3
        assert rows(path) == 0
        [rescued] = path.parent.glob("*unsaved*.sqlite")
        assert rows(rescued) == 20
        assert rescued.name in caplog.text

    def test_a_read_only_file(self, path, impatient, caplog, monkeypatch):
        """SQLite itself does the refusing. (File permissions would not stop a test that runs as root.)"""
        make_empty_log(path)
        real_connect = sqlite3.connect
        # In a folder that can be written, SQLite can create its -shm file even for a read-only database.
        shm = real_connect(path)
        shm.execute("SELECT COUNT(*) FROM decisions").fetchone()

        def connect(target, **kw):
            if target == path:
                return real_connect(f"{path.as_uri()}?mode=ro", uri=True, **kw)
            return real_connect(target, **kw)

        monkeypatch.setattr(decision_log.sqlite3, "connect", connect)
        log = DecisionLog(path)
        for n in range(20):
            log.record(costing(0.1, round=n))
        assert log.summary().decisions == 0  # what is on file, not a guess
        log.close()
        monkeypatch.undo()
        shm.close()
        assert "readonly" in caplog.text
        [rescued] = path.parent.glob("*unsaved*.sqlite")
        assert (rows(path), rows(rescued)) == (0, 20)

    def test_a_folder_that_cannot_be_used_at_all(self, tmp_path, impatient, caplog):
        (tmp_path / "file").write_text("I am not a folder")
        log = DecisionLog(tmp_path / "file" / "decisions.sqlite")
        log.record(decision())
        log.close()
        assert "1 decision" in caplog.text
        assert "lost" in caplog.text

    def test_a_problem_nobody_thought_of_leaves_nobody_waiting(self, path, impatient, monkeypatch, caplog):
        """If the log's own thread ended because of it, the next question would never be answered."""
        save, tries = decision_log._LogFile.save, []

        def fails_twice(file, rows):
            tries.append(len(rows))
            if len(tries) <= 2:
                raise RuntimeError("nobody thought of this")
            save(file, rows)

        monkeypatch.setattr(decision_log._LogFile, "save", fails_twice)
        log = DecisionLog(path)
        log.record(decision())
        answered = threading.Event()
        threading.Thread(target=lambda: (log.summary(), log.close(), answered.set()), daemon=True).start()
        assert answered.wait(timeout=5)
        assert tries == [1, 1, 1]
        assert rows(path) == 1
        assert "nobody thought of this" in caplog.text


class TestDamage:
    @staticmethod
    def filled(path, n=400):
        log = DecisionLog(path)
        for i in range(n):
            log.record(costing(0.1, round=i))
        log.close()

    @staticmethod
    def overwrite(path, start, data):
        with open(path, "r+b") as f:
            f.seek(start)
            f.write(data)

    def test_nothing_recorded_before_the_damage_counts_as_recorded_here(self, path):
        log = DecisionLog(path)
        for n in range(3):
            log.record(decision(t=float(n)))
        assert log.review(mine=True).decisions == 3
        with pytest.raises(sqlite3.ProgrammingError):
            log._ask(lambda db: db.close())  # it lets go of the file
        for old in path.parent.glob("decisions.sqlite*"):
            old.write_text("garbage")
        log.record(decision())
        assert log.review(mine=True).decisions == log.review().decisions == 1
        log.close()

    @pytest.mark.parametrize("damage", ["garbage", "header", "middle", "half"])
    def test_a_damaged_file_is_set_aside_and_a_new_one_started(self, path, damage, caplog):
        self.filled(path)
        size = path.stat().st_size
        assert size > 40_000
        if damage == "garbage":
            path.write_bytes(b"this was never a database, " * 1_000)
        elif damage == "header":
            self.overwrite(path, 0, b"\xff" * 100)
        elif damage == "middle":
            self.overwrite(path, size // 2 // 4096 * 4096, b"\xff" * 8192)
        else:
            path.write_bytes(path.read_bytes()[: size // 2])
        broken = path.read_bytes()

        with caplog.at_level(logging.WARNING), closing(DecisionLog(path)) as log:
            log.record(costing(0.25))
            assert log.summary().ev_lost == pytest.approx(0.25)
        [aside] = path.parent.glob("*damaged*.sqlite")
        assert aside.read_bytes() == broken  # kept as it was, for whoever wants to repair it
        assert aside.name in caplog.text

    def test_the_journal_moves_with_its_database(self, path):
        """Left behind, the -wal file of the old database would be taken for part of the new one."""
        self.filled(path, 2_000)
        wal = path.with_name(path.name + "-wal")
        with closing(sqlite3.connect(path)) as other:
            other.execute("PRAGMA wal_autocheckpoint = 0")
            with other:
                other.execute("UPDATE decisions SET round = -1 WHERE id = 1")
            database, journal = path.read_bytes(), wal.read_bytes()
        assert len(journal) > 4096
        # So much of the file is gone that SQLite cannot work the journal into it, and leaves it where it is.
        path.write_bytes(database[:8192])
        wal.write_bytes(journal)
        with closing(DecisionLog(path)) as log:
            log.record(decision())
            assert log.summary().decisions == 1
        [aside] = path.parent.glob("*damaged*.sqlite-wal")
        assert aside.read_bytes() == journal

    def test_a_damaged_file_that_another_program_has_open_is_set_aside_later(self, path, monkeypatch):
        """Windows lets nobody move a file that is open elsewhere. Until then nothing may be lost."""
        self.filled(path)
        self.overwrite(path, 4096 * 4, b"\xff" * 4096 * 8)
        broken, move, open_elsewhere = path.read_bytes(), os.replace, True

        def replace(old, new):
            if open_elsewhere:
                raise PermissionError(13, "The file is being used by another process", str(old))
            move(old, new)

        monkeypatch.setattr(os, "replace", replace)
        with closing(DecisionLog(path)) as log:
            log.record(costing(0.25))
            with pytest.raises(PermissionError):
                log.summary()
            assert log.waiting == (1, 0.25) and path.read_bytes() == broken
            open_elsewhere = False
            assert log.summary().ev_lost == pytest.approx(0.25) and log.waiting == (0, 0.0)
        [aside] = path.parent.glob("*damaged*.sqlite")
        assert aside.read_bytes() == broken

    def test_damaged_files_do_not_replace_each_other(self, path, monkeypatch):
        """Even if they get the same time stamp."""

        class Noon(datetime):
            now = classmethod(lambda cls: cls(2026, 12, 24, 12))

        monkeypatch.setattr(decision_log, "datetime", Noon)
        for n in range(3):
            path.write_text(f"garbage number {n}")
            make_empty_log(path)
        kept = {p.read_text() for p in path.parent.glob("*damaged*.sqlite")}
        assert kept == {"garbage number 0", "garbage number 1", "garbage number 2"}

    def test_a_log_from_another_version_is_set_aside_not_misread(self, path, caplog):
        self.filled(path, 3)
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA user_version = 99")
        with closing(DecisionLog(path)) as log:
            assert log.summary().decisions == 0
        [aside] = path.parent.glob("*damaged*.sqlite")
        assert rows(aside) == 3
        assert "99" in caplog.text

    def test_damage_while_running(self, path, caplog):
        with closing(DecisionLog(path)) as log:
            log.record(costing(0.1))
            assert log.summary().decisions == 1
            with closing(sqlite3.connect(path)) as other:
                other.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.overwrite(path, 0, b"\xff" * path.stat().st_size)
            log.record(costing(0.2))
            log.record(costing(0.3))
            assert log.summary().ev_lost == pytest.approx(0.5)
        assert "damaged" in caplog.text


CRASHING_APP = """
    import os, sys, threading, time
    from pathlib import Path
    from tests.learning.test_decision_log import costing
    from blackjack_coach.learning.decision_log import DecisionLog

    log = DecisionLog(Path(sys.argv[1]))
    if sys.argv[2] == "idle":
        for n in range(100):
            log.record(costing(0.1, round=n))
        log.summary()  # answered only after everything before it is written
        os._exit(1)
    threading.Timer(0.3, os._exit, (1,)).start()
    for n in range(10**9):
        log.record(costing(0.1, round=n))
        time.sleep(0.0002)
"""


@pytest.mark.parametrize("moment", ["idle", "busy"])
def test_a_crash_loses_nothing_that_was_written(path, moment, pytestconfig):
    app = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(CRASHING_APP), str(path), moment], cwd=pytestconfig.rootpath
    )
    assert app.returncode == 1
    with closing(DecisionLog(path)) as log:
        found = log.summary().decisions
        log.record(costing(0.1))
        assert log.summary().decisions == found + 1
    with closing(sqlite3.connect(path)) as db:
        rounds = [r for (r,) in db.execute("SELECT round FROM decisions ORDER BY id")][:-1]
    assert rounds == list(range(found))  # no gaps, nothing twice
    assert found == 100 if moment == "idle" else found > 0
    assert not list(path.parent.glob("*damaged*"))

"""The command line report on the decision log. It reads; it must never change or create a log."""

import csv
import sqlite3
from contextlib import closing

import pytest

from blackjack_coach import paths
from blackjack_coach.interfaces import Action
from blackjack_coach.learning import report
from blackjack_coach.learning.decision_log import DecisionLog

from .test_decision_log import costing, decision


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "decisions.sqlite"
    with closing(DecisionLog(path)) as log:
        for _ in range(3):
            log.record(costing(0.06, cards=(10, 6), up=10))
        log.record(costing(0.12, cards=(1, 7), up=9, chosen_from="inferred"))
        for _ in range(4):
            log.record(decision(chosen=Action.HIT))
    return path


def test_the_numbers_are_the_ones_in_the_log(path, capsys):
    assert report.main(["--log", str(path)]) == 0
    text = capsys.readouterr().out
    lines = [" ".join(line.split()) for line in text.splitlines()]
    assert "Decisions 8 (7 reported, 1 worked out from the cards)" in lines
    assert "Best move 50.0% (reported 57.1%, worked out 0.0%)" in lines
    assert "EV given up 0.3000 bets in total, 0.0375 bets per decision" in lines
    worst = lines.index("Most expensive decisions")
    assert "soft 18 (A,7) v 9" in lines[worst + 1]
    assert "0.1200" in lines[worst + 1]
    habits = lines.index("Costliest habits")
    assert lines[habits + 1] == "hard 16 v 10 hit instead of stand 3 times 0.1800"


def test_csv(path, tmp_path, capsys):
    target = tmp_path / "out.csv"
    assert report.main(["--log", str(path), "--csv", str(target)]) == 0
    assert str(target) in capsys.readouterr().out
    with open(target, newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 8


def test_the_apps_own_log_is_the_default(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    with closing(DecisionLog(paths.decision_log())) as log:
        log.record(costing(0.1))
    assert report.main([]) == 0
    assert "0.1000 bets in total" in capsys.readouterr().out


def test_a_share_of_nothing_is_not_zero_percent(tmp_path, capsys):
    path = tmp_path / "reported.sqlite"
    with closing(DecisionLog(path)) as log:
        log.record(decision(chosen=Action.HIT))
    report.main(["--log", str(path)])
    assert "(reported 100.0%, worked out -)" in capsys.readouterr().out


def test_a_csv_that_cannot_be_written(path, tmp_path, capsys):
    assert report.main(["--log", str(path), "--csv", str(tmp_path / "no" / "such" / "folder.csv")]) == 1
    assert "folder.csv" in capsys.readouterr().err


def test_an_empty_log(tmp_path, capsys):
    path = tmp_path / "empty.sqlite"
    with closing(DecisionLog(path)) as log:
        log.summary()
    assert report.main(["--log", str(path)]) == 0
    assert "No decisions" in capsys.readouterr().out


def test_a_missing_log_is_not_created(tmp_path, capsys):
    path = tmp_path / "nothing.sqlite"
    assert report.main(["--log", str(path)]) == 1
    assert "nothing.sqlite" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", ["text", "database"])
def test_a_file_that_is_not_a_log_stays_untouched(tmp_path, content, capsys):
    path = tmp_path / "holiday.sqlite"
    if content == "text":
        path.write_text("Dear diary, " * 500)
    else:
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE photos (id INTEGER)")
    before = path.read_bytes()
    assert report.main(["--log", str(path)]) == 1
    assert "holiday.sqlite" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["holiday.sqlite"]


def test_works_while_the_app_is_running(path, capsys):
    with closing(DecisionLog(path)) as log:
        log.record(costing(0.7))
        log.summary()
        assert report.main(["--log", str(path)]) == 0
    assert "1.0000 bets in total" in capsys.readouterr().out

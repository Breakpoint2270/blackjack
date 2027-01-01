"""The diary: the rounds of every session in a file of its own, for the report."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from blackjack_coach.app import diary as diary_module
from blackjack_coach.app.diary import Diary, Session
from blackjack_coach.interfaces import PlayedRound

MONDAY = 1_798_761_600.0
ROUNDS = (
    PlayedRound(1, 1, 10.0, 15.0, -0.0061, 1.31, 2, 0, 0.0),
    PlayedRound(1, 2, 12.5, None, 0.0102, 1.29, 1, 1, 0.034),
    PlayedRound(2, 1, 10.0, -10.0, None, None, unjudged=3),
)


def diary(folder: Path, started: float = MONDAY) -> Diary:
    return Diary(folder, started)


def test_the_next_session_finds_what_this_one_has_written(tmp_path) -> None:
    today = diary(tmp_path)
    today.write(ROUNDS)
    assert today.earlier() == []  # that is the present one
    assert diary(tmp_path, MONDAY + 86400).earlier() == [Session(MONDAY, ROUNDS)]


def test_a_session_is_written_anew_after_every_round(tmp_path) -> None:
    today = diary(tmp_path)
    for n in range(1, 4):
        today.write(ROUNDS[:n])
        assert [len(s.rounds) for s in diary(tmp_path, MONDAY + 60).earlier()] == [n]
    assert len(list(tmp_path.iterdir())) == 1


def test_sessions_come_in_the_order_in_which_they_were_played(tmp_path) -> None:
    for day in (3, 1, 2):
        diary(tmp_path, MONDAY + 86400 * day).write(ROUNDS[:day])
    assert [len(s.rounds) for s in diary(tmp_path).earlier()] == [1, 2, 3]


def test_two_sessions_that_begin_in_the_same_second_do_not_overwrite_each_other(tmp_path) -> None:
    diary(tmp_path).write(ROUNDS[:1])
    diary(tmp_path).write(ROUNDS[:2])
    assert sorted(len(s.rounds) for s in diary(tmp_path, MONDAY + 1).earlier()) == [1, 2]


def test_a_session_in_which_nothing_is_left_is_none(tmp_path) -> None:
    """The only round was taken back."""
    today = diary(tmp_path)
    today.write(ROUNDS[:1])
    today.write(())
    assert diary(tmp_path, MONDAY + 60).earlier() == []


def test_a_long_history_is_read_in_small_steps(tmp_path, monkeypatch) -> None:
    """Between them the window can paint. Without that, opening the report with 200 sessions stopped it for 0.2 s."""
    for day in range(5):
        diary(tmp_path, MONDAY + 86400 * day).write(ROUNDS)
    steps = []
    monkeypatch.setattr(diary_module.time, "sleep", steps.append)
    assert len(diary(tmp_path).earlier()) == len(steps) == 5
    assert 0 < min(steps) <= max(steps) <= 0.002


def test_one_damaged_file_does_not_hide_the_others(tmp_path, caplog) -> None:
    diary(tmp_path, MONDAY).write(ROUNDS)
    diary(tmp_path, MONDAY + 60).write(ROUNDS[:1])
    first, _ = sorted(tmp_path.iterdir())
    whole = first.read_text()
    for damaged in (
        whole[:-20],
        "",
        "[]",
        '{"version": 1}',
        whole.replace("15.0", '"much"'),
        whole.replace("15.0", "NaN"),
        whole.replace(f"{MONDAY}", "1e15"),  # no calendar goes that far
        whole.replace(f"{MONDAY}", "-1e12"),
        "[" * 200_000,
    ):
        caplog.clear()
        first.write_text(damaged)
        assert diary(tmp_path, MONDAY + 120).earlier() == [Session(MONDAY + 60, ROUNDS[:1])], damaged
        assert first.name in caplog.text


def test_any_damage_at_all_is_noticed_or_harmless(tmp_path) -> None:
    diary(tmp_path).write(ROUNDS * 5)
    (path,) = tmp_path.iterdir()
    whole, chance = path.read_bytes(), random.Random(5)
    for _ in range(300):
        part = bytearray(whole)
        for _ in range(chance.choice((1, 3, 30))):
            part[chance.randrange(len(part))] = chance.randrange(256)
        path.write_bytes(bytes(part[: chance.choice((len(part), chance.randrange(len(part))))]))
        for session in diary(tmp_path, MONDAY + 60).earlier():
            assert all(isinstance(r, PlayedRound) and r.stake >= 0 for r in session.rounds)


def test_what_a_later_version_has_added_is_passed_over(tmp_path) -> None:
    diary(tmp_path).write(ROUNDS)
    (path,) = tmp_path.iterdir()
    content = json.loads(path.read_text())
    content["columns"].append("weather")
    content["rounds"] = [[*row, "rain"] for row in content["rounds"]]
    path.write_text(json.dumps(content))
    assert diary(tmp_path, MONDAY + 60).earlier() == [Session(MONDAY, ROUNDS)]

    content["version"] = 2  # it says itself that it means something else
    path.write_text(json.dumps(content))
    assert diary(tmp_path, MONDAY + 60).earlier() == []


def test_what_an_earlier_version_did_not_know_is_as_if_there_was_none(tmp_path) -> None:
    diary(tmp_path).write(ROUNDS)
    (path,) = tmp_path.iterdir()
    content = json.loads(path.read_text())
    assert content["columns"].pop() == "unjudged"
    content["rounds"] = [row[:-1] for row in content["rounds"]]
    path.write_text(json.dumps(content))
    (session,) = diary(tmp_path, MONDAY + 60).earlier()
    assert session.rounds == tuple(replace(r, unjudged=0) for r in ROUNDS)

    content["columns"][2] = "bet"  # but nobody can do without the stake
    path.write_text(json.dumps(content))
    assert diary(tmp_path, MONDAY + 60).earlier() == []


def test_other_files_in_the_folder_are_left_alone(tmp_path) -> None:
    (tmp_path / "notes.txt").write_text("mine")
    diary(tmp_path).write(ROUNDS)
    assert len(diary(tmp_path, MONDAY + 60).earlier()) == 1
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_a_file_that_cannot_be_written_says_so(tmp_path) -> None:
    """Who asks for it to be written tells the user."""
    in_the_way = tmp_path / "sessions"
    in_the_way.write_text("mine")
    today = diary(in_the_way)
    with pytest.raises(OSError):
        today.write(ROUNDS)
    assert today.earlier() == [] and in_the_way.read_text() == "mine"


def test_the_folder_is_made_when_there_is_something_to_write(tmp_path) -> None:
    folder = tmp_path / "sessions"
    today = diary(folder)
    assert today.earlier() == [] and not folder.exists()
    today.write(ROUNDS[:1])
    for file in folder.iterdir():
        file.unlink()
    folder.rmdir()  # somebody has tidied up
    today.write(ROUNDS)
    assert diary(folder, MONDAY + 60).earlier() == [Session(MONDAY, ROUNDS)]

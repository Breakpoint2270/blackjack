"""Train, judge and look at the challenger from the command line, with the real maths engine."""

import subprocess
import sys

import pytest

from blackjack_coach import config, paths
from blackjack_coach.config import AppConfig
from blackjack_coach.interfaces import Rules
from blackjack_coach.learning import challenger, gate, load_advisor, training
from blackjack_coach.learning.gate import MIN_SHOES


@pytest.fixture(autouse=True)
def small(monkeypatch, tmp_path):
    """The same steps as in real life, only fewer of them, and in a home of our own."""
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(training, "SCHEDULE", ((3e-3, 300),))
    monkeypatch.setattr(gate, "ROUNDS_PER_SHOE", 1)
    monkeypatch.setattr(gate, "SAMPLES", 2_000)


def run(*args):
    return challenger.main([*args, "--workers", "1"])


def lines(capsys):
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


def test_the_whole_way(tmp_path, capsys):
    folder = ["--folder", str(tmp_path / "models")]

    assert run("status", *folder) == 0
    assert "Advice comes from the maths engine." in lines(capsys)

    assert run("train", "--shoes", "150", *folder) == 0
    out = lines(capsys)
    assert any(line.startswith("Shoes 150 (numbers 0 to 149)") for line in out)
    assert any(line.startswith("Same move as the maths engine") for line in out)
    assert (tmp_path / "models" / "challenger.npz").is_file()

    assert run("status", *folder) == 0
    assert "Verdict none yet" in lines(capsys)

    # Barely trained, so the maths engine must win. That is a result, not an error.
    assert run("evaluate", "--shoes", str(MIN_SHOES), *folder) == 0
    out = lines(capsys)
    assert any(line.startswith("Shoes 1,000 (numbers 2,000,000 to 2,000,999)") for line in out)
    assert any(line.startswith("Gain per decision -0.") for line in out)
    assert any(line.startswith("Verdict: NOT USED, because it loses") for line in out)
    assert load_advisor(tmp_path / "models", Rules()) is None

    assert run("status", *folder) == 0
    out = lines(capsys)
    assert any(line.startswith("Verdict not used, because it loses against the maths engine") for line in out)
    assert "Advice comes from the maths engine." in out


def test_it_uses_the_apps_folder_and_the_apps_rules(capsys):
    config.save(AppConfig(rules=Rules(decks=2, hit_soft_17=True, double_after_split=True)))
    assert run("train", "--shoes", "250") == 0
    assert "2 decks, dealer hits soft 17" in capsys.readouterr().out
    assert (paths.models_dir() / "challenger.npz").is_file()

    # The user moves to another table: the old challenger has no say there.
    config.save(AppConfig(rules=Rules(decks=6)))
    assert run("status") == 0
    assert "trained for other rules" in capsys.readouterr().out
    assert run("evaluate", "--shoes", "10") == 1
    assert "other rules" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["evaluate"], "train"),  # nothing to evaluate yet
        (["evaluate", "--seed", "5"], "2,000,000"),
        (["train", "--seed", "2000000"], "1,000,000"),
        (["train", "--shoes", "0"], "1,000,000"),
        (["train", "--shoes", "3"], "more shoes"),
    ],
)
def test_mistakes_are_explained_in_one_line(args, message, capsys):
    assert run(*args) == 1
    error = capsys.readouterr().err
    assert message in error
    assert "Traceback" not in error


def test_broken_settings_are_explained(capsys):
    paths.config_file().write_text("{")
    assert run("status") == 1
    assert "settings.json" in capsys.readouterr().err


def test_a_damaged_model_is_reported(capsys):
    (paths.models_dir() / "challenger.npz").write_text("rubbish")
    assert run("status") == 1
    assert "challenger.npz" in capsys.readouterr().err


def test_it_runs_as_a_module():
    got = subprocess.run(
        [sys.executable, "-W", "error", "-m", "blackjack_coach.learning.challenger", "status"],
        capture_output=True,
        text=True,
    )
    assert (got.returncode, got.stderr) == (0, "")
    assert "maths engine" in got.stdout

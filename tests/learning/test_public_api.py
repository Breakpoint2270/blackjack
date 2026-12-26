"""What the rest of the app sees of the learning package, and the principle that holds for all of it."""

import dataclasses
import inspect
import re
import sqlite3
import subprocess
import sys
from importlib import import_module
from pkgutil import iter_modules

import pytest

from blackjack_coach import learning
from blackjack_coach.learning.decision_log import DecisionLog

MODULES = [import_module(f"{learning.__name__}.{m.name}") for m in iter_modules(learning.__path__)]

#: Words for how a hand ended.
RESULT_OF_A_HAND = re.compile(
    r"won|wins?|winnings|lost|loses?|loss(es)?|results?|outcomes?|payouts?|paid|profits?|rewards?|balance|bankroll"
)
#: Expected values given up by a decision. They are known before the hand ends.
FINE = {"ev_loss", "ev_lost", "ev_lost_per_decision"}


def words_for_a_result(names):
    return [n for n in names if n not in FINE and any(RESULT_OF_A_HAND.fullmatch(w) for w in n.split("_"))]


def everything_that_takes_or_keeps_values():
    """Every function, method and record of the package, with the names of its parameters or fields."""
    for module in MODULES:
        for name, thing in vars(module).items():
            if getattr(thing, "__module__", None) != module.__name__:
                continue  # only imported here
            if dataclasses.is_dataclass(thing):
                yield f"{module.__name__}.{name}", [f.name for f in dataclasses.fields(thing)]
            functions = [thing] if inspect.isfunction(thing) else []
            if inspect.isclass(thing):
                functions = [f for f in vars(thing).values() if inspect.isfunction(f)]
            for function in functions:
                yield (
                    f"{module.__name__}.{function.__qualname__}",
                    list(inspect.signature(function).parameters),
                )


def test_no_function_takes_and_no_record_keeps_how_a_hand_ended():
    checked = dict(everything_that_takes_or_keeps_values())
    assert "blackjack_coach.learning.training.fit" in checked  # the search does find things
    assert "blackjack_coach.learning.retraining.RetrainReport" in checked
    assert len(checked) > 60
    assert {where: bad for where, names in checked.items() if (bad := words_for_a_result(names))} == {}


def test_the_decision_log_has_no_column_for_how_a_hand_ended(tmp_path):
    log = DecisionLog(tmp_path / "log.sqlite")
    log.summary()
    log.close()
    with sqlite3.connect(tmp_path / "log.sqlite") as db:
        tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        columns = [row[1] for table in tables for row in db.execute(f"PRAGMA table_info({table})")]
    db.close()
    assert "ev_loss" in columns
    assert words_for_a_result(columns) == []


@pytest.mark.parametrize("name", ["won", "hand_result", "payout", "net_win", "profit", "lost"])
def test_the_two_tests_above_would_notice(name):
    assert words_for_a_result(["cards", name]) == [name]


@pytest.mark.parametrize("name", learning.__all__)
def test_everything_promised_is_there(name):
    assert getattr(learning, name).__name__ == name


def test_a_wrong_name_is_an_ordinary_error():
    with pytest.raises(AttributeError, match="retrian"):
        _ = learning.retrian


def test_the_window_does_not_wait_for_the_heavy_libraries():
    """The app's window needs the log and the corrections. Neither may load scikit-learn or numba."""
    code = (
        "import sys; from blackjack_coach.learning import CorrectionStore, DecisionLog; "
        "print([m for m in ('sklearn', 'numba', 'scipy') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_only_training_a_challenger_needs_scikit_learn(tmp_path):
    """Windows may refuse to load it. Nothing that the app does while you play may depend on it."""
    (tmp_path / "sklearn").mkdir()
    (tmp_path / "sklearn" / "__init__.py").write_text("raise ImportError('blocked')\n")
    everything = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from blackjack_coach import learning\n"
        "for name in learning.__all__: getattr(learning, name)\n"
        "from blackjack_coach.learning import challenger\n"
        "print(challenger.main(['status', '--folder', sys.argv[1]]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", everything, str(tmp_path)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.rstrip().endswith("0"), done.stdout + done.stderr


def test_training_without_scikit_learn_says_so_before_anything_is_played(tmp_path, monkeypatch, capsys):
    from blackjack_coach.learning import challenger, training

    monkeypatch.setitem(sys.modules, "sklearn", None)  # importing it now raises ImportError
    monkeypatch.setitem(sys.modules, "sklearn.neural_network", None)
    monkeypatch.setattr(training, "play_shoe", lambda *_: pytest.fail("shoes were played"))
    assert challenger.main(["train", "--folder", str(tmp_path), "--workers", "1", "--shoes", "20"]) == 1
    assert "cannot be loaded" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())

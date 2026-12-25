"""The table at the end: it must not call anything passed that has not been shown."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from blackjack_coach.verify import checklist
from blackjack_coach.verify.checklist import CHECKS, CLAIMS, MORE, Check, Claim, look_up, run

#: Something that every Python can run and that prints a line.
PROGRAM = "platform"


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch) -> Path:
    """The folder of a small project, with two checks of its own."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    for name in ("engine.py", "panel.py"):
        (tmp_path / "src" / name).write_text("one = 1\n")
    monkeypatch.setattr(
        checklist, "CHECKS", {"good": Check(PROGRAM, ("src/engine.py",)), "bad": Check("no_such_module", ())}
    )
    monkeypatch.setattr(checklist, "MORE", ())
    return tmp_path


@pytest.fixture
def history(project) -> None:
    """The project is under version control."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed, and without it nobody can tell what has changed")
    git("init", "--quiet")
    commit()


def git(*arguments: str) -> None:
    who = ("-c", "user.name=Nobody", "-c", "user.email=nobody@example.com", "-c", "commit.gpgsign=false")
    subprocess.run(["git", *who, *arguments], check=True, capture_output=True)


def commit() -> None:
    git("add", "src")
    git("commit", "--quiet", "-m", "Work")


def test_a_check_leaves_its_command_its_output_and_its_exit_code(capsys):
    assert run("good") == 0
    text = Path("evidence/good.txt").read_text()
    first, version, *output, end = text.splitlines()
    assert first == f"$ python -m {PROGRAM}"
    assert version.startswith("unknown version, started 20")
    assert output and end.startswith("exit code 0, finished 20")
    assert capsys.readouterr().out == text


def test_what_is_shown_is_what_the_check_has_printed():
    run("good")
    printed = Path("evidence/good.txt").read_text().splitlines()[2]
    finding = look_up("good", (r"^\w+-.*",))
    assert finding.result == "PASS"
    assert finding.lines[:2] == (f"$ python -m {PROGRAM}", printed)


def test_a_check_that_fails_has_not_passed():
    assert run("bad") == 1
    finding = look_up("bad", (r"No module named.*",))
    assert finding.result == "FAIL" and finding.lines[-1] == "exit code 1"


def test_a_check_that_does_not_say_what_was_asked_for_has_not_passed():
    run("good")
    assert look_up("good", (r"^\w+-.*", r"^10,000,000 rounds.*")).result == "FAIL"


def test_a_check_that_was_never_run_has_not_passed():
    assert look_up("good", ()).result == "MISSING"
    assert look_up("README.md", ()).result == "MISSING"


def test_a_check_that_was_stopped_has_not_passed():
    run("good")
    path = Path("evidence/good.txt")
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    assert look_up("good", ()).result == "NOT FINISHED"


def test_a_check_of_older_code_has_not_passed(project, history):
    run("good")
    assert Path("evidence/good.txt").read_text().splitlines()[1].startswith("commit ")
    (project / "src" / "panel.py").write_text("one = 2\n")
    commit()
    assert look_up("good", ()).result == "PASS", "the check is not about this file"
    (project / "src" / "engine.py").write_text("one = 2\n")
    finding = look_up("good", ())
    assert finding.result == "OUT OF DATE" and "src/engine.py" in finding.lines[-1]
    run("good")
    assert look_up("good", ()).result == "OUT OF DATE", "nobody can say which code that was"
    commit()
    run("good")
    assert look_up("good", ()).result == "PASS"


def test_a_check_with_other_seeds_has_not_passed(monkeypatch):
    run("good")
    other = replace(checklist.CHECKS["good"], module=f"{PROGRAM} --seed 7")
    monkeypatch.setitem(checklist.CHECKS, "good", other)
    finding = look_up("good", ())
    assert finding.result == "OUT OF DATE"
    assert finding.lines[0] == f"$ python -m {PROGRAM}", "what was really run"
    assert finding.lines[-1] == f"asked for now: $ python -m {PROGRAM} --seed 7"


def test_a_document_must_say_it():
    Path("REVIEW.md").write_text("# Review\n\nOpen critical bugs: 1\n")
    assert look_up("REVIEW.md", (r"^Open critical bugs: 0$",)).result == "FAIL"
    Path("REVIEW.md").write_text("# Review\n\nOpen critical bugs: 0\n")
    assert look_up("REVIEW.md", (r"^Open critical bugs: 0$",)).result == "PASS"


def test_the_table_passes_only_as_a_whole(monkeypatch, capsys):
    claims = (
        Claim("It runs", {"good": ()}),
        Claim("It runs, and the other one, too", {"good": (), "bad": ()}),
    )
    monkeypatch.setattr(checklist, "CLAIMS", claims)
    assert checklist.main(["run"]) == 1
    assert checklist.main(["show"]) == 1
    text = capsys.readouterr().out
    assert "1  PASS         It runs\n" in text and "2  FAIL         It runs, and" in text
    assert text.endswith("1 of 2 passed\n")
    monkeypatch.setattr(checklist, "CLAIMS", claims[:1])
    assert checklist.main(["show"]) == 0


def test_what_was_not_asked_for_is_shown_but_does_not_decide(monkeypatch, capsys):
    monkeypatch.setattr(checklist, "CLAIMS", (Claim("It runs", {"good": ()}),))
    monkeypatch.setattr(checklist, "MORE", (Claim("The other one, too", {"bad": ()}),))
    checklist.main(["run"])
    assert checklist.main(["show"]) == 0
    text = capsys.readouterr().out
    assert "+  FAIL         The other one, too\n" in text
    assert text.endswith("1 of 1 passed, and + was not asked for\n")


def test_only_the_checks_that_are_named_are_run():
    assert checklist.main(["run", "good"]) == 0
    assert [path.name for path in Path("evidence").iterdir()] == ["good.txt"]
    with pytest.raises(SystemExit):
        checklist.main(["run", "nonsense"])


def test_everything_that_is_asked_for_has_a_check():
    assert len(CLAIMS) == 9
    sources = {source for claim in CLAIMS for source in claim.proof}
    assert sources - set(CHECKS) == {"README.md", "REVIEW.md"}
    assert set(CHECKS) - sources == {source for claim in MORE for source in claim.proof}

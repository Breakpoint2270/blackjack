"""Where the app puts its files."""

import platformdirs
import pytest

from blackjack_coach import paths


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """One where nobody has chosen another folder for the app's files."""
    monkeypatch.delenv("BLACKJACK_COACH_HOME", raising=False)
    monkeypatch.setattr(platformdirs, "user_data_dir", lambda *_, **__: str(tmp_path / "data"))
    monkeypatch.setattr(platformdirs, "user_desktop_path", lambda: tmp_path / "Desktop")
    return tmp_path


def test_what_the_user_is_to_hand_on_goes_where_they_see_it(computer):
    (computer / "Desktop").mkdir()
    assert paths.desktop() == computer / "Desktop"


def test_without_a_desktop_it_goes_to_the_other_files_of_the_app(computer):
    assert paths.desktop() is None
    assert paths.problems_dir() == computer / "data" / "problems" and paths.problems_dir().is_dir()


def test_whoever_keeps_everything_in_one_folder_gets_this_there_as_well(computer, monkeypatch):
    (computer / "Desktop").mkdir()
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(computer / "stick"))
    assert paths.desktop() is None
    assert paths.problems_dir() == computer / "stick" / "problems"


def test_a_desktop_that_cannot_be_found_out_is_none(computer, monkeypatch):
    def unknown():
        raise OSError("no such key in the registry")

    monkeypatch.setattr(platformdirs, "user_desktop_path", unknown)
    assert paths.desktop() is None

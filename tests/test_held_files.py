"""Another program holds one of our files for a moment, or for as long as the app runs. Nothing good gets lost by that."""

import time

import numpy as np
import pytest

from blackjack_coach import config, paths
from blackjack_coach.__main__ import load_settings
from blackjack_coach.config import AppConfig, UiConfig, VisionConfig
from blackjack_coach.interfaces import Rules
from blackjack_coach.vision import TableWatcher

from .test_damaged_files import TABLE, recogniser, shuffle, tidy

__all__ = ["tidy"]
MINE = AppConfig(rules=Rules(decks=2), ui=UiConfig(voice=True))


@pytest.fixture
def settings(tmp_path):
    file = tmp_path / "settings.json"
    config.save(MINE, file)
    return file


def test_a_file_is_read_as_soon_as_it_is_let_go(held, tmp_path):
    file = tmp_path / "a"
    file.write_bytes(b"what it says")
    held.names, held.patience = {"a"}, 2
    assert paths.read_file(file) == b"what it says"
    assert held.tries == 3


def test_a_file_is_replaced_as_soon_as_it_is_let_go(held, tmp_path):
    file = tmp_path / "a"
    file.write_text("old")
    held.names, held.patience = {"a"}, 2
    paths.replace_file(file, "new")
    assert file.read_text() == "new"


def test_it_is_said_when_a_file_is_not_let_go(held, tmp_path):
    file = tmp_path / "a"
    file.write_text("old")
    held.names = {"a"}
    for job in (lambda: paths.read_file(file), lambda: paths.replace_file(file, "new")):
        with pytest.raises(PermissionError):
            job()


def test_nobody_waits_for_a_file_that_is_not_there(tmp_path):
    start = time.monotonic()
    with pytest.raises(FileNotFoundError):
        paths.read_file(tmp_path / "none")
    assert time.monotonic() - start < 0.5


@pytest.mark.parametrize("name", ["settings.json", "settings-since-1.5.json"])
def test_settings_are_read_and_saved_as_soon_as_they_are_let_go(held, settings, name):
    held.names, held.patience = {name}, 2
    assert load_settings(settings) == (MINE, "", False)
    held.names, held.tries = {name}, 0
    config.save(AppConfig(), settings)
    assert config.load(settings) == AppConfig()


def test_settings_that_cannot_be_read_stay_where_they_are(held, settings):
    held.names = {"settings.json"}
    assert load_settings(settings) == (AppConfig(), "", True)
    held.names = set()
    assert load_settings(settings) == (MINE, "", False)


def test_the_other_settings_are_used_if_only_the_newer_ones_cannot_be_read(held, settings):
    held.names = {"settings-since-1.5.json"}
    assert load_settings(settings) == (AppConfig(rules=MINE.rules), "", True)


def test_files_about_the_table_that_cannot_be_read_are_not_called_damaged(held):
    held.names = {path.name for path in (recogniser(), shuffle())}
    watcher = TableWatcher(TABLE, VisionConfig())
    assert watcher.complaints == (
        "ranks-0003.npz cannot be read now, so I go on without it. Please start me again.",
        "shuffle-0001.npz cannot be read now, so I go on without it. Please start me again.",
    )
    assert watcher.process(np.full((300, 400, 3), 60, np.uint8), 0.0) == []
    held.names = set()
    assert TableWatcher(TABLE, VisionConfig()).complaints == ()

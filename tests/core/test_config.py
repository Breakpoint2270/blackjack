import json
from dataclasses import replace

import pytest

from blackjack_coach import config, paths
from blackjack_coach.config import AppConfig, ConfigError, UiConfig, VisionConfig
from blackjack_coach.interfaces import BettingConfig, Calibration, Mode, Rect, Rules, SurrenderRule


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    return tmp_path


def test_defaults_are_the_users_table():
    rules = AppConfig().rules
    assert rules.decks == 8
    assert rules.penetration == 0.5
    assert rules.hit_soft_17 is False
    assert rules.blackjack_payout == 1.5
    assert rules.double_after_split is False
    assert rules.surrender is SurrenderRule.NONE


def test_missing_file_means_defaults():
    assert config.load() == AppConfig()


def test_everything_survives_a_round_trip():
    original = AppConfig(
        rules=Rules(decks=6, hit_soft_17=True, surrender="late", penetration=0.75, max_split_hands=4),
        betting=BettingConfig(bankroll=2_500, min_bet=5, max_bet=100, bet_step=1, kelly_fraction=0.25),
        vision=VisionConfig(
            calibration=Calibration(Rect(10, 20, 800, 600), (0, 0, 1, 0.45), (0.2, 0.5, 0.8, 1)),
            fps=10,
            ask_below=0.8,
        ),
        ui=UiConfig(start_mode=Mode.SCREEN, panel_pos=(5, 6), opacity=0.8),
    )
    config.save(original)
    loaded = config.load()
    assert loaded == original
    assert loaded.rules.surrender is SurrenderRule.LATE
    assert isinstance(loaded.vision.calibration.region, Rect)


def test_saving_leaves_no_temporary_files(own_home):
    config.save(AppConfig())
    config.save(replace(AppConfig(), rules=Rules(decks=2)))
    assert [p.name for p in own_home.iterdir()] == ["settings.json"]


def test_partial_file_keeps_defaults_for_the_rest():
    paths.config_file().write_text(json.dumps({"rules": {"decks": 6}}))
    loaded = config.load()
    assert loaded.rules == Rules(decks=6)
    assert loaded.betting == BettingConfig()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "JSON object"),
        ('{"rulez": {}}', "rulez"),
        ('{"rules": {"deks": 8}}', "deks"),
        ('{"rules": {"decks": 12}}', "decks"),
        ('{"rules": {"decks": "8"}}', "whole number"),
        ('{"rules": {"hit_soft_17": "no"}}', "true or false"),
        ('{"betting": {"min_bet": true}}', "number"),
        ('{"vision": {"calibration": {"region": {"x": 0, "y": 0, "w": 0, "h": 5}}}}', "empty"),
        ('{"ui": {"start_mode": "telepathy"}}', "telepathy"),
    ],
)
def test_broken_settings_are_explained(raw, message):
    paths.config_file().write_text(raw)
    with pytest.raises(ConfigError, match=message):
        config.load()

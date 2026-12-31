import json
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from blackjack_coach import config, paths
from blackjack_coach.config import AppConfig, ConfigError, UiConfig, VisionConfig
from blackjack_coach.interfaces import (
    BettingConfig,
    Calibration,
    DoubleRule,
    Mode,
    Rect,
    Rules,
    SurrenderRule,
)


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


@pytest.mark.parametrize(
    "text",
    [
        '{"betting": {"bankroll": NaN}}',
        '{"betting": {"max_bet": Infinity}}',
        '{"vision": {"fps": NaN}}',
        '{"ui": {"panel_pos": [Infinity, 1]}}',
        '{"ui": {"pad_pos": [1, -99999999999999]}}',
        '{"ui": {"panel_pos": [1]}}',
        '{"ui": 5}',
        '{"rules": null}',
    ],
)
def test_impossible_numbers_and_groups_are_refused(text):
    with pytest.raises(ConfigError):
        config.from_dict(json.loads(text))


ANYTHING = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda inner: st.lists(inner, max_size=5) | st.dictionaries(st.text(max_size=5), inner, max_size=3),
    max_leaves=8,
)


@given(data=st.data())
def test_no_settings_file_whatsoever_is_worse_than_a_config_error(data):
    """Whatever stands in the file, the app starts: either with it, or with the usual settings and a message."""
    table = Calibration(Rect(1, 2, 300, 200), (0.0, 0.0, 1.0, 0.4), (0.0, 0.5, 1.0, 1.0))
    raw = config.to_dict(AppConfig(vision=VisionConfig(calibration=table), ui=UiConfig(panel_pos=(1, 2))))
    raw = json.loads(json.dumps(raw))
    part = raw
    while True:  # change something somewhere, at any depth
        key = data.draw(st.sampled_from(sorted(part)))
        if not isinstance(part[key], dict) or data.draw(st.booleans()):
            part[key] = data.draw(ANYTHING)
            break
        part = part[key]
    text = json.dumps(raw)
    try:
        read = config.from_dict(json.loads(text))
    except ConfigError:
        return
    assert config.from_dict(json.loads(json.dumps(config.to_dict(read), allow_nan=False))) == read


class TestTheTrainersTable:
    """blackjacktrainer.fyi shows "6D · H17 · DAS · Late surrender · 3:2 · Peek", bets from 10 to 1,000."""

    def test_its_rules_and_limits(self):
        chosen = config.for_blackjacktrainer(AppConfig())
        rules = chosen.rules
        assert (rules.decks, rules.hit_soft_17, rules.double_after_split) == (6, True, True)
        assert rules.surrender is SurrenderRule.LATE
        assert (rules.blackjack_payout, rules.dealer_peeks, rules.max_split_hands) == (1.5, True, 4)
        assert rules.double_rule is DoubleRule.ANY
        assert (chosen.betting.min_bet, chosen.betting.max_bet) == (10, 1000)

    def test_when_it_reshuffles_is_only_what_to_expect(self):
        assert config.for_blackjacktrainer(AppConfig()).rules.penetration == 0.75

    def test_everything_else_stays_as_it_was(self):
        mine = AppConfig(
            betting=BettingConfig(bankroll=1234.0, kelly_fraction=0.25, can_sit_out=False),
            ui=UiConfig(start_mode=Mode.SCREEN, opacity=0.5),
        )
        chosen = config.for_blackjacktrainer(mine)
        assert (chosen.betting.bankroll, chosen.betting.kelly_fraction, chosen.betting.can_sit_out) == (
            1234.0,
            0.25,
            False,
        )
        assert (chosen.ui, chosen.vision, chosen.learning) == (mine.ui, mine.vision, mine.learning)

    def test_it_can_be_saved_and_read_again(self):
        config.save(config.for_blackjacktrainer(AppConfig()))
        assert config.load() == config.for_blackjacktrainer(AppConfig())


@pytest.mark.parametrize("wrong", [1.0, -21.0])
def test_the_count_to_shuffle_at_has_limits(wrong):
    with pytest.raises(ValueError, match="shuffle"):
        BettingConfig(shuffle_below=wrong)

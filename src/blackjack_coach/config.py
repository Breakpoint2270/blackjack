"""User settings: one JSON file, validated on load, written atomically."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths
from .interfaces import BettingConfig, Calibration, DoubleRule, Mode, Rect, Rules, SurrenderRule

CONFIG_VERSION = 1


@dataclass(frozen=True, slots=True)
class VisionConfig:
    calibration: Calibration | None = None
    #: Captured frames per second.
    fps: float = 15.0
    #: Ask the user about a card when the recogniser is less sure than this.
    ask_below: float = 0.90
    #: A card must look the same for this many processed frames before it counts.
    confirm_frames: int = 3

    def __post_init__(self) -> None:
        if not 1.0 <= self.fps <= 60.0:
            raise ValueError("frames per second must be between 1 and 60")
        if not 0.5 <= self.ask_below <= 1.0:
            raise ValueError("the ask-below threshold must be between 0.5 and 1.0")
        if not 1 <= self.confirm_frames <= 30:
            raise ValueError("confirm frames must be between 1 and 30")


@dataclass(frozen=True, slots=True)
class UiConfig:
    start_mode: Mode = Mode.MANUAL
    panel_pos: tuple[int, int] | None = None
    pad_pos: tuple[int, int] | None = None
    opacity: float = 0.97
    #: Move the target on its own while the first cards are dealt: me, dealer, me.
    auto_target: bool = True
    #: Hotkeys that also work while the simulator has the keyboard (needs the "hotkeys" extra).
    global_hotkeys: bool = False
    #: Hold the best move back until the user has said what they would do.
    test_me: bool = False
    #: The small panel, with only the move, the count and the bet. It has its own place.
    compact: bool = False
    compact_pos: tuple[int, int] | None = None
    #: Say the best move aloud.
    voice: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_mode", Mode(self.start_mode))
        if not 0.3 <= self.opacity <= 1.0:
            raise ValueError("opacity must be between 0.3 and 1.0")


@dataclass(frozen=True, slots=True)
class LearningConfig:
    save_corrections: bool = True
    log_decisions: bool = True


@dataclass(frozen=True, slots=True)
class AppConfig:
    rules: Rules = field(default_factory=Rules)
    betting: BettingConfig = field(default_factory=BettingConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)


def for_blackjacktrainer(config: AppConfig) -> AppConfig:
    """The same settings with the table of blackjacktrainer.fyi: what it shows, and its bet limits.

    The sign says "6D · H17 · DAS · Late surrender · 3:2 · Peek", bets from 10 to 1,000. It does not say when the shoe
    is shuffled or how often a hand may be split; three quarters and up to four hands are the usual ones.
    """
    rules = dataclasses.replace(
        config.rules,
        decks=6,
        hit_soft_17=True,
        double_after_split=True,
        surrender=SurrenderRule.LATE,
        blackjack_payout=1.5,
        dealer_peeks=True,
        double_rule=DoubleRule.ANY,
        max_split_hands=4,
        penetration=0.75,
    )
    step = min(config.betting.bet_step, 1000.0)
    betting = dataclasses.replace(config.betting, min_bet=10.0, max_bet=1000.0, bet_step=step)
    return dataclasses.replace(config, rules=rules, betting=betting)


class ConfigError(ValueError):
    """The settings file cannot be used. The message says what to fix."""


def to_dict(config: AppConfig) -> dict[str, Any]:
    return {"version": CONFIG_VERSION, **dataclasses.asdict(config)}


def from_dict(raw: dict[str, Any]) -> AppConfig:
    """Build a config from parsed JSON. Missing keys take their default; wrong ones raise ConfigError."""
    if not isinstance(raw, dict):
        raise ConfigError("the settings file must contain a JSON object")
    sections = {
        "rules": Rules,
        "betting": BettingConfig,
        "vision": VisionConfig,
        "ui": UiConfig,
        "learning": LearningConfig,
    }
    unknown = set(raw) - set(sections) - {"version"}
    if unknown:
        raise ConfigError(f"unknown section(s) in the settings file: {', '.join(sorted(unknown))}")
    built: dict[str, Any] = {}
    for name, cls in sections.items():
        if not isinstance(raw.get(name, {}), dict):
            raise ConfigError(f"{name!r} must be a group of settings")
        values = dict(raw.get(name, {}))
        known = {f.name: f for f in dataclasses.fields(cls)}
        extra = set(values) - set(known)
        if extra:
            raise ConfigError(f"unknown setting(s) in {name!r}: {', '.join(sorted(extra))}")
        try:
            if name == "vision" and values.get("calibration") is not None:
                values["calibration"] = _calibration(values["calibration"])
            for key in ("panel_pos", "compact_pos", "pad_pos"):
                if name == "ui" and values.get(key) is not None:
                    values[key] = _place(*values[key])
            for key, value in values.items():
                _check_type(known[key].default, value)
            built[name] = cls(**values)
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ConfigError(f"bad setting in {name!r}: {exc}") from exc
    return AppConfig(**built)


def _check_type(default: Any, value: Any) -> None:
    """JSON has no schema: catch "yes" for a bool or "8" for a number before it misbehaves later."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"expected true or false, got {value!r}")
    elif isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"expected a whole number, got {value!r}")
    elif isinstance(default, float) and (
        isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
    ):
        raise TypeError(f"expected a number, got {value!r}")


def _place(x: Any, y: Any) -> tuple[int, int]:
    """Where a window was. No desktop is larger than this, and Qt cannot take much larger numbers."""
    if not max(abs(x), abs(y)) <= 100_000:
        raise ValueError(f"({x}, {y}) is on no screen")
    return int(x), int(y)


def _calibration(raw: dict[str, Any]) -> Calibration:
    region = raw["region"]
    rect = Rect(*(int(region[k]) for k in ("x", "y", "w", "h")))
    if rect.w <= 0 or rect.h <= 0:
        raise ValueError("the screen region is empty")
    zones = []
    for key in ("dealer_zone", "player_zone"):
        left, top, right, bottom = (float(v) for v in raw[key])
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"{key} must be fractions between 0 and 1")
        zones.append((left, top, right, bottom))
    return Calibration(rect, *zones)


def load(path: Path | None = None) -> AppConfig:
    """Read the settings; a missing file means defaults."""
    path = path or paths.config_file()
    try:
        text = path.read_text(encoding="utf-8-sig")  # as some editors on Windows write it
    except FileNotFoundError:
        return AppConfig()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON (line {exc.lineno}): {exc.msg}") from exc
    except (ValueError, RecursionError) as exc:  # a number with thousands of digits, or endless brackets
        raise ConfigError(f"{path} cannot be read: {exc}") from exc
    return from_dict(raw)


def save(config: AppConfig, path: Path | None = None) -> None:
    """Write the settings so that a crash half-way never leaves a broken file."""
    path = path or paths.config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(to_dict(config), f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

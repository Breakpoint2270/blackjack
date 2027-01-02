"""User settings: JSON, validated on load, written atomically."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths
from .interfaces import BettingConfig, Calibration, DoubleRule, Mode, Rect, Rules, SurrenderRule

log = logging.getLogger(__name__)

CONFIG_VERSION = 1
#: Settings that version 1.4 does not know. It refuses a file with such a setting, and then all the usual settings are
#: used. So that one can go back to it, they are kept in a second file. What is added later belongs here, too.
_SINCE_1_5 = {"ui": ("compact", "compact_pos", "voice")}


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


class HeldError(OSError):
    """A settings file is there but cannot be read, for now. ``config`` is what is known without it. Who saves that loses
    the rest.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__("the settings cannot be read now")
        self.config = config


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
        raw = _read(path)
    except FileNotFoundError:
        return AppConfig()
    except OSError as problem:
        raise HeldError(AppConfig()) from problem
    config = from_dict(raw)
    try:
        return from_dict(_with_later_ones(raw, _read(_second(path))))
    except FileNotFoundError:
        return config
    except OSError as problem:
        raise HeldError(config) from problem
    except (ConfigError, UnicodeDecodeError) as problem:
        log.warning("The newer settings cannot be read, so the usual ones are used for them: %s", problem)
        return config


def save(config: AppConfig, path: Path | None = None) -> None:
    """Write the settings so that a crash half-way never leaves a broken file."""
    path = path or paths.config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    first, second = to_dict(config), {"version": CONFIG_VERSION}
    for section, names in _SINCE_1_5.items():
        second[section] = {name: first[section].pop(name) for name in names}
    _write(_second(path), second)
    _write(path, first)


def _second(path: Path) -> Path:
    return path.with_name(f"{path.stem}-since-1.5{path.suffix}")


def _with_later_ones(raw: dict[str, Any], second: Any) -> dict[str, Any]:
    """With the settings of the second file. An even later version may have written more into it."""
    merged = dict(raw)
    for section, names in _SINCE_1_5.items():
        values = second.get(section, {}) if isinstance(second, dict) else None
        if not isinstance(values, dict):
            raise ConfigError("the second settings file must contain groups of settings")
        merged[section] = raw.get(section, {}) | {name: values[name] for name in names if name in values}
    return merged


def _read(path: Path) -> Any:
    text = paths.read_file(path).decode("utf-8-sig")  # as some editors on Windows write it
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON (line {exc.lineno}): {exc.msg}") from exc
    except (ValueError, RecursionError) as exc:  # a number with thousands of digits, or endless brackets
        raise ConfigError(f"{path} cannot be read: {exc}") from exc


def _write(path: Path, content: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2)
            f.write("\n")
        paths.patiently(lambda: os.replace(tmp, path))
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

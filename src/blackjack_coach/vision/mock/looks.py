"""What a blackjack table can look like. One seed gives one ``Look``.

Real simulators differ in felt, fonts, card faces, how a hand is fanned out, how fast things move and what
else lies around on the table. ``random_look`` draws all of that independently, so that card recognition
has to cope with combinations nobody designed. ``THEMES`` are a few fixed, hand-picked looks for the window.

Some font families and layouts are *held out*: training and tuning never see them, and the accuracy on them
is reported separately. That is the honest estimate for a simulator we have never seen.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo

type RGB = tuple[int, int, int]

# --------------------------------------------------------------------------------------------------
# Fonts
# --------------------------------------------------------------------------------------------------

#: Used for ranks and texts if the computer has them. Names from Linux, Windows and macOS.
_FAMILIES = (
    "Arial", "Arial Narrow", "Avenir Next", "Baskerville", "Bitstream Charter", "Bookman Old Style",
    "Consolas", "Courier 10 Pitch", "Courier New", "DejaVu Sans", "DejaVu Sans Mono", "DejaVu Serif",
    "Droid Sans Fallback", "FreeMono", "FreeSans", "FreeSerif", "Garamond", "Georgia", "Gill Sans",
    "Helvetica", "Helvetica Neue", "IPAGothic", "IPAPGothic", "Impact", "Inter", "Inter Display",
    "Liberation Mono", "Liberation Sans", "Liberation Serif", "Loma", "Menlo", "Nimbus Mono PS",
    "Nimbus Roman", "Nimbus Sans", "Nimbus Sans Narrow", "Noto Mono", "Noto Sans Mono", "P052",
    "Palatino Linotype", "Rockwell", "Segoe UI", "Tahoma", "Times New Roman", "Trebuchet MS",
    "URW Bookman", "Verdana", "WenQuanYi Zen Hei",
)  # fmt: skip

#: Never used for training or tuning.
HELD_OUT_FAMILIES = (
    "C059", "Caladea", "Calibri", "Cambria", "Carlito", "Century Gothic", "Century Schoolbook",
    "Didot", "Futura", "JetBrains Mono", "URW Gothic",
)  # fmt: skip


@lru_cache(maxsize=1)
def _installed() -> frozenset[str]:
    # Two foundries of one family are listed as "C059 [urw]" and "C059 [UKWN]".
    return frozenset(name.split(" [")[0] for name in QFontDatabase.families())


def families(*, held_out: bool = False) -> tuple[str, ...]:
    """Font families of this computer that may be used, in a fixed order."""
    wanted = HELD_OUT_FAMILIES if held_out else _FAMILIES
    found = tuple(name for name in wanted if name in _installed())
    if found:
        return found
    # A computer with none of them: whatever the generic names lead to.
    return tuple(dict.fromkeys(QFontInfo(QFont(generic)).family() for generic in ("Sans Serif", "Serif")))


# --------------------------------------------------------------------------------------------------
# Parts of a look
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CardStyle:
    height: float  # of my own cards, in final pixels
    aspect: float  # width / height
    corner: float  # corner radius / width
    paper: RGB
    paper_end: RGB  # the face may fade towards this at the bottom
    border: float  # line width in pixels, 0 for none
    border_colour: RGB
    inner_frame: bool  # a thin line just inside the edge, around everything
    shadow: float  # opacity 0..1
    shadow_size: float  # blur radius / card height
    # The index: rank and small suit in the corner.
    font: str
    weight: int
    italic: bool
    squeeze: float  # horizontal scaling of the rank
    embolden: float  # extra outline / rank height
    rank_height: float  # height of a capital letter / card height
    margin: tuple[float, float]  # left and top margin of the index / card height
    centred_index: bool  # ranks centred in the index column, not left-aligned
    ten: str  # "10" or "T"
    ten_gap: float  # change of the gap between 1 and 0 / rank height
    suit_place: str  # "below", "beside" or "none"
    suit_size: float  # / rank height
    lower_index: str  # "rotated", "upright" or "none"
    four_corners: bool
    colours: tuple[RGB, RGB, RGB, RGB]  # spades, hearts, diamonds, clubs
    # The middle of the face.
    face: str  # "pips", "big suit", "jumbo" or "blank"
    court: str  # "picture", "letter" or "crown"
    suit_width: float  # suits drawn wider or narrower
    # The back.
    back: str  # "lattice", "stripes", "plain" or "logo"
    back_colour: RGB
    back_margin: float  # white rim / width
    #: Cards are stored as pictures of this scale and stretched to size, like a web page does.
    raster: float = 1.0


@dataclass(frozen=True, slots=True)
class Fan:
    """How the cards of one hand are laid out, as offsets from one card to the next."""

    kind: str  # "side", "fan", "diagonal", "cascade" (downwards) or "rows" (a second row for long hands)
    dx: float  # / card width
    dy: float  # / card height
    centred: bool  # the hand is re-centred when a card is added


@dataclass(frozen=True, slots=True)
class Area:
    """Part of the table, as fractions of its width and height."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.left, self.top, self.right, self.bottom


@dataclass(frozen=True, slots=True)
class Board:
    """Where the hands lie."""

    name: str
    dealer: Area
    player: Area
    seats: tuple[Area, ...]
    my_place: int  # how many other players sit before me


@dataclass(frozen=True, slots=True)
class TableStyle:
    felt: RGB
    felt_edge: RGB  # colour towards the rim
    texture: float  # strength of the noise
    rail: RGB | None  # a wooden or leather rim
    print_colour: RGB  # texts on the felt
    ui_font: str
    title_font: str
    texts: bool  # "BLACKJACK PAYS 3 TO 2" and friends
    arc_text: bool
    spots: bool  # betting circles
    shoe: bool
    chips: bool
    buttons: str  # "bar", "column" or "none"
    button_colour: RGB
    button_text: RGB
    badge: str  # "none", "pill", "light pill", "disc", "light disc" or "text"
    badge_place: str  # "above", "below", "right" or "overlap"
    message: str  # "outline", "box", "ribbon" or "light box"
    highlight: RGB | None  # glow around the active hand
    dim_inactive: float  # darkening of cards that are not in play, 0 for none
    counter: bool  # "Cards left 312"
    status_bar: bool  # balance and bet


@dataclass(frozen=True, slots=True)
class Motion:
    """How things move, in seconds at normal speed."""

    arrival: str  # "slide", "slide and flip", "pop" or "fade"
    slide: float
    flip: float
    shift: float  # re-centring and splitting; 0 jumps
    interval: float  # from one card to the next
    deal_at_once: bool  # the first cards appear together
    clear: str  # "vanish", "fade" or "sweep"
    clear_one_by_one: bool
    result_time: float  # how long the finished table stays
    empty_time: float  # from clearing to the first card of the next round
    bets_message: bool
    shuffle_time: float
    shuffle_before_clearing: bool
    pointer: bool


@dataclass(frozen=True, slots=True)
class Look:
    name: str
    card: CardStyle
    table: TableStyle
    board: Board
    motion: Motion
    my_fan: Fan
    dealer_fan: Fan
    dealer_scale: float  # size of the dealer's cards relative to mine
    others_scale: float
    hole_card_left: bool  # the dealer's hidden card lies left of the open one
    zoom: float  # everything is drawn at 1/zoom and scaled, like a zoomed browser page
    blur: float  # softness of the final picture, sigma in pixels
    seed: int = 0
    held_out: tuple[str, ...] = ()  # "font" and/or "layout"


# --------------------------------------------------------------------------------------------------
# Choices
# --------------------------------------------------------------------------------------------------

_FELTS: tuple[tuple[RGB, RGB], ...] = (
    ((22, 105, 62), (9, 56, 32)),
    ((14, 92, 60), (5, 40, 28)),
    ((38, 128, 74), (18, 78, 44)),
    ((0, 110, 80), (0, 60, 50)),
    ((24, 74, 140), (8, 28, 66)),
    ((30, 60, 110), (14, 26, 54)),
    ((128, 24, 40), (62, 8, 18)),
    ((88, 32, 104), (38, 10, 50)),
    ((44, 48, 56), (18, 20, 25)),
    ((20, 22, 30), (8, 9, 14)),
    ((92, 64, 42), (48, 32, 20)),
    ((0, 120, 130), (0, 62, 74)),
    ((70, 130, 90), (52, 104, 70)),
)
_LIGHT_PAGES: tuple[tuple[RGB, RGB], ...] = (
    ((240, 242, 245), (232, 235, 240)),
    ((226, 236, 228), (214, 226, 216)),
    ((205, 214, 224), (190, 200, 212)),
    ((236, 228, 210), (224, 214, 192)),
)
_PAPERS: tuple[RGB, ...] = (
    (255, 255, 255), (255, 255, 255), (255, 255, 255), (252, 252, 250), (255, 253, 244),
    (250, 246, 232), (246, 248, 252), (243, 243, 243),
)  # fmt: skip
_REDS: tuple[RGB, ...] = (
    (214, 24, 36), (200, 16, 46), (178, 0, 0), (230, 40, 40), (255, 0, 0), (192, 57, 43), (165, 28, 48),
)  # fmt: skip
_BLACKS: tuple[RGB, ...] = ((0, 0, 0), (16, 16, 18), (30, 32, 38), (12, 20, 36), (44, 44, 44))
_BLUES: tuple[RGB, ...] = ((20, 70, 200), (0, 102, 204), (30, 90, 220), (36, 64, 150))
_GREENS: tuple[RGB, ...] = ((0, 128, 60), (20, 120, 40), (0, 145, 70), (30, 105, 60))
_ORANGES: tuple[RGB, ...] = ((226, 110, 0), (240, 130, 20))
_BACKS: tuple[RGB, ...] = (
    (178, 24, 40), (28, 62, 140), (24, 92, 66), (92, 34, 110), (40, 44, 54), (196, 110, 20),
)  # fmt: skip

#: Fans that training and tuning may use, and the layout they never see.
_FAN_KINDS = ("side", "side", "fan", "fan", "diagonal", "diagonal", "cascade")
HELD_OUT_FAN = "rows"
HELD_OUT_BOARD = "sideways"


def _board(name: str, seats: int, rng: random.Random) -> Board:
    """Areas for dealer, me and the other seats. Between 0.36 and 0.48 there is room for printed texts."""
    if name == "sideways":  # held out: dealer and player next to each other
        others = (
            Area(0.03, 0.60, 0.25, 0.84),
            Area(0.27, 0.60, 0.49, 0.84),
            Area(0.62, 0.07, 0.84, 0.32),
        )
        return Board(name, Area(0.04, 0.14, 0.47, 0.50), Area(0.51, 0.40, 0.975, 0.80), others[:seats], 0)
    if name == "row":  # everybody in one line
        slots = seats + 1
        mine = rng.randrange(slots)
        weights = [1.7 if n == mine else 1.0 for n in range(slots)]
        edge, areas = 0.015, []
        for w in weights:
            width = 0.97 * w / sum(weights)
            areas.append(Area(edge + 0.008, 0.50, edge + width - 0.008, 0.82))
            edge += width
        player = areas.pop(mine)
        return Board(name, Area(0.24, 0.06, 0.76, 0.36), player, tuple(areas), mine)
    if name == "corner":  # left-aligned page layout
        others = (
            Area(0.72, 0.08, 0.985, 0.33),
            Area(0.72, 0.36, 0.985, 0.60),
            Area(0.72, 0.62, 0.985, 0.85),
        )
        return Board(name, Area(0.03, 0.08, 0.68, 0.38), Area(0.03, 0.48, 0.68, 0.82), others[:seats], 0)
    # "classic": dealer on top, me below, others at the sides
    others = (
        Area(0.015, 0.40, 0.225, 0.66),
        Area(0.775, 0.40, 0.985, 0.66),
        Area(0.015, 0.07, 0.225, 0.33),
    )
    player = Area(0.24, 0.48, 0.76, 0.82) if seats else Area(0.10, 0.48, 0.90, 0.82)
    return Board(name, Area(0.26, 0.06, 0.74, 0.36), player, others[:seats], min(1, seats))


def _colours(rng: random.Random) -> tuple[RGB, RGB, RGB, RGB]:
    black, red = rng.choice(_BLACKS), rng.choice(_REDS)
    if rng.random() < 0.3:  # four-colour deck
        diamonds = rng.choice(_BLUES if rng.random() < 0.8 else _ORANGES)
        return black, red, diamonds, rng.choice(_GREENS)
    return black, red, red, black


def _random_card(rng: random.Random, font: str, *, seats: int, small_table: bool) -> CardStyle:
    if seats >= 2 or small_table:
        height = rng.uniform(72, 125)
    elif seats:
        height = rng.uniform(76, 150)
    else:
        height = rng.choice([rng.uniform(70, 110), rng.uniform(100, 160), rng.uniform(150, 200)])
    size = rng.choices(["small", "medium", "large", "jumbo"], [2, 4, 3, 1.4])[0]
    rank = {
        "small": rng.uniform(0.105, 0.14),
        "medium": rng.uniform(0.14, 0.20),
        "large": rng.uniform(0.20, 0.27),
        "jumbo": rng.uniform(0.30, 0.38),
    }[size]
    rank = max(rank, 9.0 / height)  # smaller than nine pixels nobody can read
    simple = rng.random() < 0.35
    face = (
        "jumbo" if size == "jumbo" else rng.choice(["big suit", "big suit", "blank"] if simple else ["pips"])
    )
    court = rng.choice(
        ["letter", "crown", "picture"] if simple else ["picture", "picture", "picture", "crown"]
    )
    paper = rng.choice(_PAPERS)
    fade = rng.choice([0, 0, 0, 6, 14])
    suit_place = rng.choices(["below", "beside", "none"], [7, 1.3, 1])[0]
    if size == "jumbo":
        suit_place = rng.choice(["below", "none"])
    lower = rng.choices(["rotated", "upright", "none"], [6, 1, 2])[0]
    if size == "jumbo":
        lower = "none"
    margin = rng.uniform(0.028, 0.085)
    border = rng.choice([0, 0, 1, 1, 1, 1.5, 2])
    # White on white: overlapping cards need a line or a shadow between them.
    shadow = rng.choice([0, 0, 0.25, 0.35, 0.5, 0.6] if border else [0.3, 0.4, 0.5, 0.6])
    return CardStyle(
        height=height,
        aspect=rng.uniform(0.64, 0.74),
        corner=rng.choice([0.02, 0.05, 0.07, 0.09, 0.12, 0.15]),
        paper=paper,
        paper_end=tuple(max(0, c - fade) for c in paper),  # type: ignore[arg-type]
        border=border,
        border_colour=rng.choice([(0, 0, 0), (60, 60, 60), (130, 130, 130), (190, 190, 190), (40, 50, 70)]),
        inner_frame=rng.random() < 0.05,
        shadow=shadow,
        shadow_size=rng.uniform(0.02, 0.08),
        font=font,
        weight=rng.choices([400, 500, 600, 700, 800], [3, 1.5, 1.5, 6, 1])[0],
        italic=rng.random() < 0.03,
        squeeze=rng.choice([1.0, 1.0, 1.0, rng.uniform(0.68, 0.95), rng.uniform(1.0, 1.12)]),
        embolden=rng.choice([0, 0, 0, rng.uniform(0.0, 0.05)]),
        rank_height=rank,
        margin=(margin * rng.uniform(0.8, 1.2), margin * rng.uniform(0.8, 1.4)),
        centred_index=rng.random() < 0.7,
        ten="T" if rng.random() < 0.12 else "10",
        ten_gap=rng.choice([0, 0, 0, rng.uniform(-0.12, 0.05)]),
        suit_place=suit_place,
        suit_size=rng.uniform(0.6, 1.05),
        lower_index=lower,
        four_corners=lower == "rotated" and rng.random() < 0.06,
        colours=_colours(rng),
        face=face,
        court=court,
        suit_width=rng.uniform(0.86, 1.1),
        back=rng.choice(["lattice", "lattice", "stripes", "plain", "logo"]),
        back_colour=rng.choice(_BACKS),
        back_margin=rng.choice([0, 0.05, 0.07, 0.1]),
        raster=rng.choice([1.0, 1.0, 1.0, rng.uniform(0.62, 1.0), rng.uniform(1.0, 2.2)]),
    )


def _random_table(rng: random.Random, fonts: Sequence[str]) -> TableStyle:
    light = rng.random() < 0.08
    felt, edge = rng.choice(_LIGHT_PAGES if light else _FELTS)
    dark_text = (40, 44, 52)
    return TableStyle(
        felt=felt,
        felt_edge=edge,
        texture=0.0 if light else rng.choice([0, 2.0, 4.0, 7.0]),
        rail=None if light else rng.choice([None, None, (72, 44, 24), (30, 22, 18), (110, 74, 38)]),
        print_colour=dark_text if light else rng.choice([(240, 214, 120), (235, 235, 235), (255, 190, 60)]),
        ui_font=rng.choice(fonts),
        title_font=rng.choice(fonts),
        texts=rng.random() < 0.75,
        arc_text=rng.random() < 0.4,
        spots=rng.random() < 0.5,
        shoe=rng.random() < 0.6,
        chips=rng.random() < 0.8,
        buttons=rng.choice(["bar", "bar", "bar", "column", "none"]),
        button_colour=rng.choice(
            [(36, 40, 48), (190, 30, 45), (230, 170, 40), (245, 245, 245), (28, 110, 200)]
        ),
        button_text=(255, 255, 255),
        badge=rng.choice(["none", "pill", "light pill", "disc", "light disc", "text"]),
        badge_place=rng.choice(["above", "below", "right", "overlap"]),
        message=rng.choice(["outline", "box", "ribbon", "light box"]),
        highlight=rng.choice([None, None, (255, 215, 0), (80, 200, 255), (255, 255, 255)]),
        dim_inactive=rng.choice([0, 0, 0, 0, rng.uniform(0.15, 0.4)]),
        counter=rng.random() < 0.4,
        status_bar=rng.random() < 0.6,
    )


def _random_motion(rng: random.Random) -> Motion:
    arrival = rng.choices(["slide", "slide and flip", "pop", "fade"], [6, 1.5, 2, 1])[0]
    slide = rng.uniform(0.18, 0.45)
    return Motion(
        arrival=arrival,
        slide=slide,
        flip=rng.choice([0.0, rng.uniform(0.15, 0.35), rng.uniform(0.2, 0.45)]),
        shift=rng.choice([0.0, rng.uniform(0.12, 0.35), rng.uniform(0.12, 0.35)]),
        interval=rng.uniform(0.52, 0.72),
        deal_at_once=arrival == "pop" and rng.random() < 0.4,
        clear=rng.choice(["vanish", "vanish", "fade", "sweep"]),
        clear_one_by_one=rng.random() < 0.15,
        result_time=rng.uniform(0.9, 2.2),
        empty_time=rng.choice([rng.uniform(0.0, 0.25), rng.uniform(0.3, 1.0), rng.uniform(1.0, 2.0)]),
        bets_message=rng.random() < 0.6,
        shuffle_time=rng.uniform(1.4, 3.0),
        shuffle_before_clearing=rng.random() < 0.15,
        pointer=rng.random() < 0.6,
    )


def _fan(kind: str, rng: random.Random, *, centred: bool) -> Fan:
    if kind == "side":
        return Fan(kind, 1 + rng.uniform(0.03, 0.14), 0.0, centred)
    if kind == "fan":
        return Fan(kind, rng.uniform(0.24, 0.55), 0.0, centred)
    if kind == "diagonal":
        return Fan(kind, rng.uniform(0.2, 0.42), rng.choice([-1, 1, 1]) * rng.uniform(0.05, 0.16), centred)
    if kind == "rows":
        return Fan(kind, 1 + rng.uniform(0.02, 0.1), rng.uniform(0.5, 1.05), centred)
    return Fan("cascade", rng.uniform(0.0, 0.08), rng.uniform(0.3, 0.36), False)


def random_look(seed: int, *, seats: int = 0, max_hands: int = 2, held_out: Sequence[str] = ()) -> Look:
    """The look that belongs to ``seed``.

    ``held_out`` may name "font" and "layout": the look then uses a font family or a layout that training
    never sees. By default it only uses the ones training may see.
    """
    rng = random.Random(f"mock look {seed}")
    seen = families()
    index_font = rng.choice(families(held_out=True) if "font" in held_out else seen)
    fonts = families(held_out=True) if "font" in held_out else seen
    card = _random_card(rng, index_font, seats=seats, small_table=max_hands > 2)
    centred = rng.random() < 0.65
    if "layout" in held_out:
        board = _board(HELD_OUT_BOARD, seats, rng)
        mine = _fan(HELD_OUT_FAN, rng, centred=centred)
    else:
        board = _board(rng.choice(["classic", "classic", "row", "corner"]), seats, rng)
        mine = _fan(rng.choice(_FAN_KINDS), rng, centred=centred)
    if mine.kind in ("cascade", "rows"):  # these need height
        card = replace(card, height=min(card.height, 105.0), rank_height=max(card.rank_height, 0.12))
        if card.rank_height > 0.24:
            card = replace(card, rank_height=0.2, face="pips", lower_index="rotated")
    dealers = _fan(
        rng.choice(["side", "side", mine.kind if mine.kind in ("side", "fan", "diagonal") else "fan"]),
        rng,
        centred=centred,
    )
    return Look(
        name=f"random {seed}",
        card=card,
        table=_random_table(rng, fonts),
        board=board,
        motion=_random_motion(rng),
        my_fan=mine,
        dealer_fan=dealers,
        dealer_scale=rng.choice([1.0, 1.0, 1.0, 0.9]),
        others_scale=rng.choice([1.0, 0.85, 0.75]),
        hole_card_left=rng.random() < 0.3,
        zoom=rng.choice([1.0, 1.0, 1.0, rng.uniform(0.8, 1.35)]),
        blur=rng.choice([0, 0, 0, 0, rng.uniform(0.3, 0.65)]),
        seed=seed,
        held_out=tuple(held_out),
    )

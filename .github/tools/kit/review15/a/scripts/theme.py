"""The simulator's colours change between two rounds, as README allows. Is the game read rightly from then on?

python theme.py FIRST_SEED NUMBER KIND [rounds] [-v] [--trainer]     KIND: one of KINDS
"""
import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from dataclasses import replace
import numpy as np
import table as T
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision.mock.scene import Scene


def dim(rgb, k):
    return tuple(round(k * v) for v in rgb)


def felt(k, print_k=None):
    def change(look):
        t = look.table
        return replace(look, table=replace(t, felt=dim(t.felt, k), felt_edge=dim(t.felt_edge, k),
                                           print_colour=dim(t.print_colour, print_k or k),
                                           rail=dim(t.rail, k) if t.rail else None))
    return change


def other_colour(look):
    t = look.table
    return replace(look, table=replace(t, felt=t.felt[::-1], felt_edge=t.felt_edge[::-1]))


KINDS = {"half as bright": felt(0.5), "0.7 as bright": felt(0.7), "0.35 as bright": felt(0.35),
         "other colour": other_colour, "brighter": felt(1.6), "only the cloth": felt(0.5, 1.0)}


def as_on(matrix):
    """The whole picture as a screen with another colour profile gets it: on a Mac a picture of the screen has the colours of
    that screen's profile. White and grey stay as they are."""
    line = np.arange(256) / 255
    line = np.where(line <= 0.04045, line / 12.92, ((line + 0.055) / 1.055) ** 2.4)

    def change(frame):  # B, G, R
        light = line[frame][:, :, ::-1] @ np.array(matrix).T
        out = np.clip(light, 0, 1)
        out = np.where(out <= 0.0031308, 12.92 * out, 1.055 * out ** (1 / 2.4) - 0.055)
        return np.round(255 * out[:, :, ::-1]).astype(np.uint8)
    change.of_the_picture = True
    return change


TO_P3 = ((0.8225, 0.1774, 0.0), (0.0332, 0.9669, 0.0), (0.0171, 0.0724, 0.9108))
KINDS["other screen"] = as_on(TO_P3)


class Theme(T.Play):
    """From round ``since`` on, the table is drawn in the other colours."""

    def __init__(self, seed, change, *, since=2, **how):
        self.change, self.since, self.switched, self._other = change, since, False, {}
        self._pictures_of = {}
        super().__init__(seed, lambda desktop, rng: iter(()), calm=True, **how)

    @property
    def _table_now(self):
        scene = self._scene
        if not self.switched and self._line.round >= self.since and not scene.cards_at(self._played):
            self.switched, self._frame = True, None
            self.log.append((f"{self._pictures / mw.FPS:.1f}", "the colours change"))
        if self._frame is None:
            if self.switched:
                other = self._other.get("x")
                if getattr(self.change, "of_the_picture", False):
                    frame = self.change(scene.frame(self._played))
                else:
                    if other is None:
                        line = scene.timeline
                        line.look = self.change(line.look)
                        other = self._other["x"] = Scene(line)
                    frame = other.frame(self._played).copy()
            else:
                frame = scene.frame(self._played).copy()
            self._frame = self.desktop.zoom, frame
        return self._frame[1]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    first, number, kind = int(args[0]), int(args[1]), args[2]
    rounds = int(args[3]) if len(args) > 3 else 4
    good = 0
    for seed in range(first, first + number):
        game = Theme(seed, KINDS[kind], rounds=rounds, trainer="--trainer" in sys.argv)
        game.play()
        good += game.report("-v" in sys.argv)
        print("       dark at the end:", game.watch._table._memory.dark, "new rounds:", game.new_rounds)
    print(kind, good, "of", number, "right all the time")

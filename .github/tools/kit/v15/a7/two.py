import importlib.util, sys
sys.path.insert(0, "/tmp/work/v15/a7"); sys.argv = ["x"]
import phantoms2 as P
def load(path):
    spec = importlib.util.spec_from_file_location("blackjack_coach.vision.finder_x", path); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); return mod
old, new = load("/tmp/work/v15/a7/v0.py"), load("/home/user/blackjack-15c/src/blackjack_coach/vision/finder.py")
import random, cv2
def case(seed, k, mod):
    rng = random.Random(seed); names = (*P.THEMES, None, None, None); name = rng.choice(names)
    scene, t = P.shown(seed, name, 1.0, rng); look = P.learn(scene, t)
    for n in range(6):
        other = name if n < 3 else rng.choice(names)
        scene, t = P.shown(seed + 1000 + 7 * n, other, rng.choice((0.6, 0.8, 1.0, 1.25, 1.5)), rng)
        desktop = P.Desktop(rng); desktop.at = rng.randint(0, 700), rng.randint(0, 300); table = scene.frame(t)
        picture = P.page_of_text(*P.SCREEN) if n % 2 else None
        if n % 2:
            h, w = table.shape[:2]; x, y = desktop.at; cut = picture[y:y + h, x:x + w]; cut[:] = table[:cut.shape[0], :cut.shape[1]]
        else:
            picture = desktop.picture(table, P.Rect(0, 0, *P.SCREEN))
        if n == k:
            f = mod.TableFinder(look); got = f.find(picture)
            print(seed, name, other, "want", desktop.at, table.shape[1::-1], "got", got)
            return
for seed, k in ((21071, 0), (21090, 1)):
    for mod in (old, new): case(seed, k, mod)

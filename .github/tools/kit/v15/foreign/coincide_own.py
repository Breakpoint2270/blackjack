import sys, random
sys.argv = ["x", "0", "0", "trainer"]
exec(open("/tmp/work/v15/foreign/coincide.py").read().split('if __name__')[0])
shown = 0
for seed in range(1000, 1060):
    rng = random.Random(seed); seats = rng.randrange(3); mine = moments(scene("trainer", seed, seats))
    for a in mine:
        if not a[1]: continue
        for b in mine:
            if a[0] < b[0] <= a[0] + 5 and b[2] == a[2] and len(b[1]) >= 3:
                n = there(a[1], b[1], (0.5, 0.5))
                if not RULES["half"](n, len(a[1]), len(b[1])):
                    print(seed, seats, a[0], b[0], "there", n, [(l, round(f[0]), round(f[1])) for l, f in a[1]], "->", [(l, round(f[0]), round(f[1])) for l, f in b[1]], "h", round(a[1][0][1][3])); shown += 1
                    break
        if shown > 9: break
    if shown > 9: break

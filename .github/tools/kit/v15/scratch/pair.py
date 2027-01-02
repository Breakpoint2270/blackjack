from tests.vision.test_tracker import *
def run(a, b, qa="", qb="", settle=None):
    table = Table()
    table.show(f"{a}p@460,400{qa}", pictures=12)
    table.show(f"{a}p@415,400{qa} 9d@500,100", pictures=12)
    table.show(f"{a}p@415,400{qa} {b}p@505,400{qb} 9d@500,100", pictures=20)
    if settle:
        mine = next(h for h in table.tracker.hands if h.zone is Zone.PLAYER)
        print("  ", table.tracker.compare(HandTotal(mine.cards, settle)))
    print(a, b, qa, qb, settle, [type(e).__name__ + str(getattr(e, "hands", getattr(e, "label", ""))) for e in table.show(f"{a}p@300,400{qa} {b}p@620,400{qb} 9d@500,100", pictures=12)])
run("Q", "Q")
run("Q", "Q", "?")
run("6", "Q", "?", "", "20")
run("6", "Q", "", "", "20")
run("3", "5")
run("Q", "K")
run("Q", "K", "?")
print("----- longer, and overlapping cards")
def run2(a, b, qa="", qb="", settle=None, x=(500, 520), to=(300, 620)):
    table = Table()
    table.show(f"{a}p@{x[0]},400{qa} {b}p@{x[1]},400{qb} 9d@500,100", pictures=20)
    if settle:
        mine = next(h for h in table.tracker.hands if h.zone is Zone.PLAYER)
        table.tracker.compare(HandTotal(mine.cards, settle))
    for n in range(40):
        for e in table.show(f"{a}p@{to[0]},400{qa} {b}p@{to[1]},400{qb} 9d@500,100"):
            print("  ", a, b, qa, qb, settle, x, n, type(e).__name__ + str(getattr(e, "hands", getattr(e, "label", ""))))
for x in ((500, 520), (415, 505)):
    for args in (("Q", "Q"), ("Q", "Q", "?"), ("6", "Q", "?", "", "20"), ("6", "Q", "", "", "20")):
        run2(*args, x=x)
        print()

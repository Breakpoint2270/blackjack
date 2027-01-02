import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
from blackjack_coach.app import eyes as E
plain = E._MovingTable._is_another_game
def asked(self, table):
    seen, missing = self.has_been_seen, self._missing
    shown = []
    inner = self._same_round
    def spied(picture):
        out = inner(picture); shown.append(out); return out
    self._same_round = spied
    out = plain(self, table); self._same_round = inner
    print(f"   SPY t {table.t:.1f} another game? {out}: been seen {seen}, missing for {None if missing is None else round(table.t - missing, 1)}, same round {shown}, changes its print {self._changes_its_print}", flush=True)
    return out
E._MovingTable._is_another_game = asked
same = E._is_same_round
def spied(known, shown):
    print("   SPY known", [(l, r.x, r.y) for l, r in known], "shown", [(l, r.x, r.y) for l, r in shown], flush=True)
    return same(known, shown)
E._is_same_round = spied
exec(open("/tmp/work/v15/foreign/samefelt.py").read())

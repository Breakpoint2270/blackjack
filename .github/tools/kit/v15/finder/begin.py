import sys
from blackjack_coach.verify import moved_window as m
for seed in map(int, sys.argv[1:]):
    for rounds in (1, 3):
        table = m.Table(seed, "the simulator started later", rounds, seed % 3 != 1)
        game = m._Game(table, calm=True)
        line = game._line
        dealt, game2 = [], m._Game(m.Table(seed, "moved", rounds, seed % 3 != 1), calm=True)
        t_turn = None
        while game2._line.finished_at is None or game2._played < game2._line.finished_at:
            n = len(game2.dealt)
            game2._play_on()
            if len(game2.dealt) >= 3 and t_turn is None and game2._my_turn():
                t_turn = round(game2._played, 2)
        print(seed, "rounds", rounds, "begins at", round(game._played, 2), "finished at", line.finished_at and round(line.finished_at, 2), "dealt", len(game.dealt), "| first turn", t_turn, "ends", round(game2._line.finished_at, 2), "cards", len(game2.dealt))

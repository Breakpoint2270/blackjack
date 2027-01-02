#!/bin/bash
# bench.sh TREE NAME [GAMES]: the same quick games (tracker alone) for any tree, 4 at a time; results in /tmp/work/v15/bench/NAME
TREE=$1; OUT=/tmp/work/v15/bench/$2; N=${3:-8}; mkdir -p "$OUT"; rm -f "$OUT"/*.txt
cd "$TREE" && . /tmp/work/recount/env.sh && export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp PY OUT N
one() { name=$1; first=$2; shift 2; $PY /tmp/work/review15/a/scripts/fuzz_tracker.py $first $N --seconds 400 --notes 9 "$@" 2>&1 | grep -v propagate | cut -c1-900 > "$OUT/$name.txt"; }
export -f one
xargs -P 4 -L 1 bash -c 'one "$@"' _ <<'L'
normal_a 30700000 --split
normal_b 30700008 --split
normal_c 30700016 --split
normal_d 30700024 --split
tired 30001000 --split --tired 1
fps7 30002000 --split --fps 7
fps4 30003000 --split --fps 4
stop25 30004000 --split --stop 0.25
stop60 30005000 --split --stop 0.6
still 30006000 --split --still
rnd_tired 30007000 --split --look random --tired 1
rnd_fps5 30008000 --split --look random --fps 5
rnd_stop40 30009000 --split --look random --stop 0.4
rnd_normal 30012000 --split --look random
speed18 30010000 --split --speed 1.8
speed25 30011000 --split --speed 2.5
speed05 30013000 --split --speed 0.5
L
bash /tmp/work/v15/bench/show.sh "$2"

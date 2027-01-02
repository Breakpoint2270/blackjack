#!/bin/bash
# bench.sh TREE NAME [GAMES]: the same quick games (tracker alone) for any tree, 4 at a time; results in /tmp/work/v15/bench/NAME
TREE=$1; OUT=/tmp/work/v15/bench/$2; N=${3:-8}; mkdir -p "$OUT"; rm -f "$OUT"/*.txt
cd "$TREE" && . /tmp/work/recount/env.sh && export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp PY OUT N
one() { name=$1; first=$2; shift 2; $PY /tmp/work/review15/a/scripts/fuzz_tracker.py $first $N --seconds 400 --notes 9 "$@" 2>&1 | grep -v propagate | cut -c1-900 > "$OUT/$name.txt"; }
export -f one
xargs -P 4 -L 1 bash -c 'one "$@"' _ <<'L'
normal_a 30700700 --split
normal_b 30700708 --split
normal_c 30700716 --split
normal_d 30700724 --split
tired 30001700 --split --tired 1
fps7 30002700 --split --fps 7
fps4 30003700 --split --fps 4
stop25 30004700 --split --stop 0.25
stop60 30005700 --split --stop 0.6
still 30006700 --split --still
rnd_tired 30007700 --split --look random --tired 1
rnd_fps5 30008700 --split --look random --fps 5
rnd_stop40 30009700 --split --look random --stop 0.4
rnd_normal 30012700 --split --look random
speed18 30010700 --split --speed 1.8
speed25 30011700 --split --speed 2.5
speed05 30013700 --split --speed 0.5
L
bash /tmp/work/v15/bench/show.sh "$2"

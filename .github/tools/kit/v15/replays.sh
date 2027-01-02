#!/bin/bash
# The rounds of the first review that went wrong, replayed from pixels with the tree TREE as the reviewer did. replays.sh OUT
cd $TREE; . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts
export OUT=$1; mkdir -p $OUT; export PY
one() {
  set -- $1; where=$1; shift
  s=${where%%:*}; r=${where##*:}
  timeout 300 $PY /tmp/work/review15/a/scripts/replay_pixels2.py $s 1 "$@" --rounds 12 --since $r --until $r --trace $r --notes 6 --delay 0.6 > $OUT/$s.$r.txt 2>&1
  echo "$where $* | $(grep -v "propagate\|moving" $OUT/$s.$r.txt | tail -2 | tr '\n' ' ' | cut -c1-330)"
}
export -f one
xargs -P 4 -d '\n' -I{} bash -c 'one "{}"' <<LIST
30700007:8 --boxes offered
30700010:4 --boxes offered
30700017:11 --boxes offered
30700019:7 --boxes offered
30700034:7 --boxes offered
30006016:7 --split --still
30006015:12 --split --still
30006010:6 --split --still
30010006:8 --split --speed 1.8
30010001:6 --split --speed 1.8
30010002:12 --split --speed 1.8
30010005:12 --split --speed 1.8
30002003:1 --split --fps 7
30002007:5 --split --fps 7
30002007:12 --split --fps 7
LIST

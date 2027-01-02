#!/bin/bash
# own.sh TREE FIRST COUNT OPTIONS: my own cards that were missed in quick games without pixels (two processes)
TREE=$1; first=$2; n=$3; shift 3; cd $TREE && . /tmp/work/recount/env.sh; export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts
half=$((n/2))
for k in 0 1; do $PY /tmp/work/review15/a/scripts/fuzz_tracker.py $((first+k*half)) $half --seconds 400 --notes 60 "$@" 2>&1 | grep -v propagate > /tmp/work/v15/bench/own.$k.$$ & done; wait
cat /tmp/work/v15/bench/own.?.$$ | grep "player\|torn\|doubled\|wrong" | sed 's/  /\n/g' | grep "player\|torn\|doubled\|began\|round\|hand\|twice\|again" | grep -v "other, never" | cut -c1-260 | head -${SHOW:-30}; rm -f /tmp/work/v15/bench/own.?.$$

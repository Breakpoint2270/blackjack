#!/bin/bash
# m57.sh TREE NAME: the reviewer's hit cards that are misread for a moment, five runs at once
cd $1 && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/b/scripts TMPDIR=/tmp/work/review15/b/tmp OUT=/tmp/work/review15/mine/m57_$2 PY
mkdir -p $OUT
one() { f=$OUT/$(echo $* | tr ' ' '_').txt; timeout 200 $PY /tmp/work/review15/b/scripts/t58_trace_of_57.py 0 900 $* 0 keep=1 fps=15 seconds=100 > $f 2>&1; }
export -f one
printf '%s\n' "0.5 3190001 16 trainer" "0.5 3190001 16 casino" "0.7 3190001 16 classic" "1.0 3190001 16 classic" "0.5 3190002 16 modern" | xargs -P 4 -L 1 bash -c 'one "$@"' _
for f in $OUT/*.txt; do echo "== $(basename $f .txt): $(python3 /tmp/work/review15/b/scripts/t58_differences.py $f | wc -l) rounds differ"; python3 /tmp/work/review15/b/scripts/t58_differences.py $f | cut -c1-230; done

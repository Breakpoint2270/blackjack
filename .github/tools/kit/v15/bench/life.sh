#!/bin/bash
# life.sh CARD BEFORE AFTER SEED 1 OPTIONS (TREE=... for another tree)
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp
timeout 100 $PY /tmp/work/v15/bench/life.py "$@" 2>&1 | grep -v propagate

#!/bin/bash
# t.sh FROM TO SEED 1 OPTIONS: the trace with my code (TREE=... for another)
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp
timeout 100 $PY /tmp/work/v15/bench/trace.py "$@" 2>&1 | grep -v propagate

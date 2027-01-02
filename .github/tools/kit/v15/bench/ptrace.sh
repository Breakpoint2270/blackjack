#!/bin/bash
# ptrace.sh FROM TO ZONE SPIES SEED 1 [options of replay_pixels]  (SPIES may be "")
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp
timeout 110 $PY /tmp/work/v15/bench/ptrace.py "$@" 2>&1 | grep -v propagate

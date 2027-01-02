#!/bin/bash
# Runs a script of the second reviewer with my code:   rb.sh tNN_name.py ARGUMENTS
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/b/scripts TMPDIR=/tmp/work/review15/mytmp
mkdir -p "$TMPDIR"
timeout ${LIMIT:-110} $PY "/tmp/work/review15/b/scripts/$1" "${@:2}" 2>&1 | grep -v propagate

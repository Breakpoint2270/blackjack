#!/bin/bash
# Runs a script of the first reviewer with my code:   ra.sh name.py ARGUMENTS
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts TMPDIR=/tmp/work/review15/mytmp
mkdir -p "$TMPDIR"
timeout ${LIMIT:-110} $PY "/tmp/work/review15/a/scripts/$1" "${@:2}" 2>&1 | grep -v propagate

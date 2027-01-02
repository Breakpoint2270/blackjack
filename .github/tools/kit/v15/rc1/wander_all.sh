#!/bin/bash
# wander_all.sh TREE NAME : games in which every pair is split, and games with a wandering pointer
export TREE=$1; cd $TREE; . /tmp/work/recount/env.sh; export PYTHONPATH=$TREE/src
OUT=/tmp/work/v15/rc1/wander_$2.log; : > $OUT
SPLIT=1 NOPOINTER=1 $PY /tmp/work/v15/rc1/wander.py "$2 splits" 73000 16 4 3 trainer 6 2>&1 | grep -v propagate >> $OUT
$PY /tmp/work/v15/rc1/wander.py "$2 pointer" 71000 16 4 3 trainer 4 2>&1 | grep -v propagate >> $OUT
SPLIT=1 NOPOINTER=1 $PY /tmp/work/v15/rc1/wander.py "$2 splits" 74000 12 4 1 trainer 6 2>&1 | grep -v propagate >> $OUT
echo done >> $OUT

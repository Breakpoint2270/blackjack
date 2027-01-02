#!/bin/bash
# splits_both.sh FIRST COUNT SEATS ROUNDS
cd /home/user/blackjack-15c; . /tmp/work/recount/env.sh; export PY
for T in /home/user/blackjack-15 /tmp/work/v15/rc9/tree; do
  N=$(basename $T); [ $N = tree ] && N=rc9
  ( cd $T; export TREE=$T PYTHONPATH=$T/src; timeout 1500 $PY /tmp/work/v15/rc1/splits.py $N $1 $2 4 $3 $4 2>&1 | grep -v propagate > /tmp/work/v15/rc1/splits_$N.log )
done
echo done

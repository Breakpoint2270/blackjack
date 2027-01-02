#!/bin/bash
T=/tmp/work/v15/rc11/tree
bash /tmp/work/v15/bench/bench.sh $T os12 5; bash /tmp/work/v15/bench/fresh.sh $T of12 6; bash /tmp/work/v15/bench/third.sh $T ot12 6
echo bench done
bash /tmp/work/v15/rc1/wander_all.sh $T rc11
echo wander done

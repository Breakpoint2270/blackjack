#!/bin/bash
T=/tmp/work/v15/rc10/tree
bash /tmp/work/v15/bench/bench.sh $T os11 5; bash /tmp/work/v15/bench/fresh.sh $T of11 6; bash /tmp/work/v15/bench/third.sh $T ot11 6
echo bench done
bash /tmp/work/v15/rc1/wander_all.sh $T rc10
echo wander done

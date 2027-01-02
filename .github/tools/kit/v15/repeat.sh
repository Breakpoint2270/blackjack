#!/bin/bash
# repeat.sh TREE TIMES AT_ONCE TEST...: the same tests over and over; how often did they fail?
cd $1 && . /tmp/work/recount/env.sh; export TREE=$1; n=$2; p=$3; shift 3
seq $n | xargs -P $p -I{} bash -c '"$0" -m pytest -q -p no:cacheprovider "$@" 2>&1 | grep "passed\|failed" | tail -1' $PY "$@" | sort | sed 's/ in .*//' | uniq -c

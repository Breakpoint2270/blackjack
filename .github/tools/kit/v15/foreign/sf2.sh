#!/bin/bash
# sf.sh TREE ARGS of samefelt2.py
cd $1 && . /tmp/work/recount/env.sh; export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts; timeout ${LIMIT:-280} $PY /tmp/work/v15/foreign/samefelt2.py "${@:2}" 2>&1 | grep -v "propagate"

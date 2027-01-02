#!/bin/bash
# sf.sh TREE ARGS of samefelt.py
cd $1 && . /tmp/work/recount/env.sh; export PYTHONPATH=$PYTHONPATH:/tmp/work/review15/a/scripts; timeout ${LIMIT:-280} $PY /tmp/work/v15/foreign/samefelt.py "${@:2}" 2>&1 | grep -v "propagate"

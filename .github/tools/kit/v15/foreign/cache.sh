#!/bin/bash
cd /home/user/blackjack-15c; export TREE=$PWD; . /tmp/work/recount/env.sh
nice -n 15 $PY /tmp/work/v15/foreign/cache.py b $(seq 500 539) &
nice -n 15 $PY /tmp/work/v15/foreign/cache.py a 5 $(seq 100 129) &
wait

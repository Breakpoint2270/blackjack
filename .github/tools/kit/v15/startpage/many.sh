#!/bin/bash
# many.sh TREE OUT AT_ONCE "KIND SEED OPTIONS" ...   plays several start page games at once
export TREE=$1; OUT=$2; N=$3; shift 3; mkdir -p "$OUT"
printf '%s\n' "$@" | xargs -P "$N" -d '\n' -I{} bash -c 'name=$(echo "{}" | tr " " "_"); LIMIT=110 bash /tmp/work/review15/ra.sh start_page.py {} 2>&1 | grep -v propagate > '"$OUT"'/$name.txt; tail -1 '"$OUT"'/$name.txt | cut -c1-200'

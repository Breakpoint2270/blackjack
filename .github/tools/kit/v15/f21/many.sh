#!/bin/bash
# many.sh OUTFOLDER "ARGS OF t40" ...  three at a time with the tree in TREE
out=$1; shift; mkdir -p "$out"
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'n=$(echo "{}" | tr " =." "___"); LIMIT=170 bash /tmp/work/review15/rb.sh t40_fast_table.py {} > "'$out'/$n.txt" 2>&1'
echo done >> "$out/done"

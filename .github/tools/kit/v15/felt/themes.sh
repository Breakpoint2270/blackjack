#!/bin/bash
# themes.sh TREE OUT: the reviewer's games in which the colours change between two rounds, all kinds, practice table and made-up ones
export TREE=$1; OUT=$2; mkdir -p $OUT; export LIMIT=290
one() { IFS='|' read seed kind opt <<< "$1"; f="$OUT/$seed.${kind// /_}$opt.txt"; bash /tmp/work/review15/ra.sh theme.py $seed 1 "$kind" 6 $opt -v > "$f" 2>&1; echo "$1 : $(grep -v propagate "$f" | tail -1 | cut -c1-200)"; }
export -f one; export OUT
for k in "half as bright" "0.7 as bright" "0.35 as bright" "other colour" "brighter" "only the cloth" "other screen"; do
  echo "31300010|$k|--trainer"; echo "31300020|$k|"; echo "31300021|$k|"
done | xargs -d '\n' -P 3 -I{} bash -c 'one "{}"'

#!/bin/bash
# sfmany.sh TREE OUT AT_ONCE "ARGS" ...   plays same-felt games, AT_ONCE at a time
T=$1; O=$2; N=$3; shift 3; mkdir -p $O
printf '%s\n' "$@" | xargs -P $N -I{} bash -c 'n=$(echo "{}" | tr -d " -"); /usr/bin/env bash /tmp/work/v15/foreign/sf.sh '$T' {} > '$O'/$n.txt 2>&1; echo "$n done" >> '$O'/log'

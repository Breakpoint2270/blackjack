#!/bin/bash
# The two checks of whole games with the code of a given tree, going on where they stopped.   final.sh TREE FOLDER
cd "$1" && . /tmp/work/recount/env.sh
mkdir -p "$2"
echo "$3" >> "$2/code"
$PY /tmp/work/v15/window/resumable.py moving 4900000 10 4 "$2/moving" > "$2/moving.txt" 2>&1
$PY /tmp/work/v15/window/resumable.py window 4800000 10 4 "$2/window" > "$2/window.txt" 2>&1
echo finished > "$2/finished"

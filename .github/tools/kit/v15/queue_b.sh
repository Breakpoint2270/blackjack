#!/bin/bash
# queue_b.sh TREE OUT [SECTION ...]: the quick checks of reading, windows, start pages and other tables with one tree
export TREE=$1 O=$2; shift 2; WANT=" ${*:-tall misses win start replays m57 theme same pairs mishaps finder} "; mkdir -p $O
cd $TREE; . /tmp/work/recount/env.sh; export PY
say() { echo "$(date -u +%H:%M:%S) $*" >> $O/stages; }
has() { [[ "$WANT" == *" $1 "* ]]; }
if has tall; then say tall
  (cd /tmp/work/v15/rc1; printf '%s\n' "60000 60 8 1 trainer 0.51" "60000 60 8 1 trainer 0.75" "60000 60 8 1 trainer 1.0" "60000 60 8 1 random 0.51" "60000 60 8 1 random 1.0" | xargs -P 4 -I{} bash -c '$PY tall.py {} > $O/tall_$(echo {} | tr " " "_").txt 2>&1'); fi
if has misses; then say misses; (cd /tmp/work/v15/rc1; timeout 900 $PY misses.py 62000 40 6 4 > $O/misses.txt 2>&1); fi
if has win; then say win; (cd /tmp/work/v15/a7; timeout 400 $PY win.py 4812017 "darkened" 3 1 1 > $O/win.txt 2>&1); fi
if has start; then say start; bash /tmp/work/v15/startpage/many.sh $TREE $O/start 3 "nothing 17 --seats 3" "nothing 18 --seats 3" "nothing 19 --seats 1" "dialog 21 --seats 2" "dialog 22 --seats 3" "dark 23 --seats 1" "dark 24 --seats 3" "picture 25 --seats 3" "picture 26 --seats 0" "betting 27 --seats 3" "betting 28 --seats 2" "nothing 29 --seats 2" > $O/start.txt 2>&1; fi
if has replays; then say replays; bash /tmp/work/v15/replays.sh $O/replays > $O/replays.txt 2>&1; fi
if has m57; then say m57; bash /tmp/work/review15/mine/m57.sh $TREE $(basename $O) > $O/m57.txt 2>&1; fi
if has theme; then say theme; LIMIT=400 bash /tmp/work/review15/ra.sh theme.py 31300010 1 "other screen" 6 --trainer > $O/theme.txt 2>&1; fi
if has same; then say same; bash /tmp/work/v15/foreign/sfmany.sh $TREE $O/same 3 "31600001 1 --trainer" "31600005 1 --trainer" "31600011 1" "31600013 1" "31600014 1" "31600015 1" "31600016 1" "31600017 1" "31600021 1 --trainer --blank" "31600022 1 --blank"; fi
if has pairs; then say pairs; LIMIT=900 bash /tmp/work/review15/ra.sh pairs_of_tables.py 100 6 500 25 > $O/pairs.txt 2>&1; fi
if has mishaps; then say mishaps; LIMIT=400 bash /tmp/work/review15/ra.sh mishaps.py "other table" 31000300 1 -v > $O/mishaps.txt 2>&1; LIMIT=400 bash /tmp/work/review15/ra.sh which_way.py "other table" 31000300 1 > $O/which.txt 2>&1; fi
if has finder; then say finder; (cd /tmp/work/v15/finder; timeout 900 $PY recording.py > $O/recording.txt 2>&1; timeout 900 $PY phantoms.py 2000 60 > $O/phantoms.txt 2>&1); fi
say done

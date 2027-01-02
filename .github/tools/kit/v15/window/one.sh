# one.sh SUFFIX "SEED|KIND|ANIMATED": plays one whole game, trace in t<seed><suffix>.txt
cd /home/user/blackjack-15 && . /tmp/work/recount/env.sh
IFS='|' read -r seed kind animated <<< "$2"
timeout 900 $PY /tmp/work/v15/finder/trace.py "$seed" "$kind" "$animated" > /tmp/work/v15/window/t$seed$1.txt 2>&1
echo "$2: $(tail -n 1 /tmp/work/v15/window/t$seed$1.txt | cut -c1-100)"

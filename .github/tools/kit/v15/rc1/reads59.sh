cd /home/user/blackjack-15c; export TREE=/tmp/work/v15/rc9/tree; . /tmp/work/recount/env.sh; cd /tmp/work/v15/rc1
SPLIT=1 NOPOINTER=1 READS="74.5 79.3 380 720 200 530" timeout 900 $PY wander.py r74004 74004 1 1 1 trainer 6

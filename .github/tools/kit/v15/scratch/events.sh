# events.sh TREE NAME [four|more]   the same games with any version, every third picture and every one
T=$1; N=$2; cd $T; . /tmp/work/recount/env.sh; export PYTHONPATH=$T/src
mkdir -p /tmp/work/v15/scratch/ev
J="4000102:3:1512x806:4:-3:trainer 4000103:3:1512x806:4:-4:trainer 4000200:2:1512x806:4:-3:trainer 4000205:3:1100x720:4:-5:trainer 4000301:1:1512x806:4:0:trainer 4000302:3:1512x806:3:0:trainer"
[ "$3" = more ] && J="$J 4000303:2:1100x720:4:-3:random 4000304:3:1400x900:3:-3:random 4000305:1:900x600:4:-4:random 4000306:3:1104x588:4:0:random 4000307:2:1512x806:4:-6:trainer 4000308:0:1512x806:4:-5:trainer"
$PY /tmp/work/v15/scratch/events.py /tmp/work/v15/scratch/ev/$N.pkl 4 $J

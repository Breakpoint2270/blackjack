# events_two.sh OLD_COMMIT: the same whole games with an older version and with this one. Every event is compared.
set -e
cd "$TREE"; git fetch -q --depth 1 origin "$1"; git worktree add -q --force /tmp/work/old FETCH_HEAD
bash /tmp/work/v15/scratch/events.sh /tmp/work/old old more > /dev/null 2>&1
bash /tmp/work/v15/scratch/events.sh "$TREE" new more > /dev/null 2>&1
$PY -I /tmp/work/v15/scratch/events_diff.py /tmp/work/v15/scratch/ev/old.pkl /tmp/work/v15/scratch/ev/new.pkl | cut -c1-260

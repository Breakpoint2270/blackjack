# quickest.sh "TREE NAME TREE NAME" TIMES JOB...   the same pictures read by several versions at the same time, TIMES times; the quickest time of each picture counts
read -ra V <<< "$1"; TIMES=$2; shift 2; . /tmp/work/recount/env.sh
D=/tmp/work/v15/scratch/ev/quick; mkdir -p $D
for k in $(seq $TIMES); do for ((n = 0; n < ${#V[@]}; n += 2)); do (cd ${V[n]}; PYTHONPATH=${V[n]}/src $PY /tmp/work/v15/scratch/events.py $D/${V[n+1]}.$k.pkl 2 "$@" > /dev/null) & done; wait; done
python3 -I - "$TIMES" "${V[@]}" <<'P'
import sys, pickle
times, v = int(sys.argv[1]), sys.argv[2:]
names = v[1::2]; d = "/tmp/work/v15/scratch/ev/quick/"
runs = {n: [pickle.load(open(f"{d}{n}.{k}.pkl", "rb")) for k in range(1, times + 1)] for n in names}
whole = {n: [] for n in names}
for j in runs[names[0]][0]:
    line = j
    first = None
    for n in names:
        q = [min(t) for t in zip(*(r[j][3] for r in runs[n]))]; whole[n] += q
        order = sorted(range(len(q)), key=lambda i: -q[i]) if first is None else first; first = order
        top = order[: max(1, len(q) // 10)]
        line += f"   {n}: mean {sum(q) / len(q):.1f}, slowest tenth {sum(q[i] for i in top) / len(top):.0f}"
    print(line, "   events", "the same" if all(runs[n][0][j][0] == runs[names[0]][0][j][0] for n in names) else "DIFFERENT")
for n in names: q = sorted(whole[n]); print(f"{n}: {len(q)} pictures, mean {sum(q) / len(q):.1f}, median {q[len(q) // 2]:.0f}, 90% {q[int(.9 * len(q))]:.0f}, 97% {q[int(.97 * len(q))]:.0f}, longest {q[-1]:.0f} ms")
P

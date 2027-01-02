# the 289 comparison games: all13.sh TREE SUFFIX
bash /tmp/work/v15/bench/bench.sh "$1" "os$2" 5; bash /tmp/work/v15/bench/fresh.sh "$1" "of$2" 6; bash /tmp/work/v15/bench/third.sh "$1" "ot$2" 6
for n in os of ot; do bash /tmp/work/v15/bench/show.sh "$n$2" "${n}12" | cut -c1-230; done

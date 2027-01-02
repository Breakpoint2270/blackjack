# batch.sh SUFFIX "SEED|KIND|ANIMATED" ...: plays whole games, four at a time
suffix=$1; shift
printf '%s\0' "$@" | xargs -0 -P 4 -n 1 bash /tmp/work/v15/window/one.sh "$suffix"

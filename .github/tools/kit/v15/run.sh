# run.sh FILES...: the tests named, quietly
cd ${TREE:-/home/user/blackjack-15} && . /tmp/work/recount/env.sh
$PY -m pytest -q -p no:cacheprovider "$@" 2>&1 | tail -${TAIL:-25}

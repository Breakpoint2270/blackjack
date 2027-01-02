# freeze.sh NAME [TREE]: a copy of the working files, for long runs while I go on editing
T=${2:-/home/user/blackjack-15c}; D=/tmp/work/v15/frozen/$1
[ -e "$D" ] && { echo "exists: $D"; exit 1; }
mkdir -p "$D"; cd "$T" && git ls-files -z --cached --others --exclude-standard | xargs -0 cp --parents -t "$D"; echo "$D"

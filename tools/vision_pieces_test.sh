#!/usr/bin/env bash
# Offline config regression. No Docker, SSH, credentials or local settings needed.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/scripts"
cp scripts/config.sh "$tmp/scripts/"
ln -s "$PWD/zig" "$tmp/zig"
cd "$tmp"
probe() (
    unset VISION_PIECES IMAGE
    if (( $# )); then VISION_PIECES=$1; fi
    SESSIONS_DIR=/head
    WORKER_SESSIONS_DIR=/worker
    source scripts/config.sh || exit 1
    dsv41_engine_env flags
    printf '%s\n' "$IMAGE" "$SESSIONS_DIR" "$WORKER_SESSIONS_DIR" "${flags[@]}" "${engine_patches[@]##*/}"
)
probe > default
probe 0 > off
cmp default off
probe 1 > on
if probe bad > /dev/null 2>&1; then exit 1; fi
[[ $(head -1 off) != "$(head -1 on)" ]]
grep -Fxq /head-vision-pieces-v1 on
grep -Fxq /worker-vision-pieces-v1 on
grep -Fxq TF_DSV41_PREFILL_PIECES=1 on
[[ $(grep -c '^900[123]-.*\.patch$' on) == 3 ]]
tail -n +2 off > stock
tail -n +2 on | sed -e 's|-vision-pieces-v1$||' -e '/^TF_DSV41_PREFILL_PIECES=1$/d' -e '/^900[123]-.*\.patch$/d' > filtered
cmp stock filtered
echo "VISION_PIECES configuration checks passed"

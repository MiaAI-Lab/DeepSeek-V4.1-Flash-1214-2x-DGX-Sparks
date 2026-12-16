#!/usr/bin/env bash
# World-3 Triton AOT assets: enumerate needs for ranks 0,1,2 in parallel (CPU, single-threaded each),
# then compile the missing sm_121 cubins once over the union, and sync the assets to both workers.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export COMM_BACKEND="${COMM_BACKEND:-nccl}" VISION="${VISION:-0}"
source ./scripts/config.sh
REF_DIR="$CACHE_ROOT/triton-ref-${REF_TF_REV:0:8}"
TOOLS_DIR="$CACHE_ROOT/triton-tools-${REF_RECIPE_REV:0:8}"
[[ -d "$REF_DIR" && -d "$TOOLS_DIR" ]] || die "missing $REF_DIR or $TOOLS_DIR"
[[ -s "$ASSETS_DIR/sigs.json" && -s "$ASSETS_DIR/rope.bin" ]] || die "missing sigs.json/rope.bin in $ASSETS_DIR"

dsv41_engine_env AOT_ENV
ENV_FLAGS=(); for kv in "${AOT_ENV[@]}"; do ENV_FLAGS+=(-e "$kv"); done
mkdir -p "$LOG_DIR"
pids=()
for r in 0 1 2; do
  log "enumerating AOT needs, rank $r of 3"
  docker run --rm --network none --user "$(id -u):$(id -g)" "${ENV_FLAGS[@]}" -e "TF_TP_RANK=$r" \
    -v "$ASSETS_DIR:/assets" "$IMAGE" tf-dsv41-assets aot-needs /assets/sigs.json "/assets/needs-r$r.json" \
    > "$LOG_DIR/aot-needs-r$r.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || die "aot-needs failed (see $LOG_DIR/aot-needs-r*.log)"; done
for r in 0 1 2; do
  log "compiling missing cubins for rank $r"
  docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton-cache \
    -v "$ASSETS_DIR:/assets" -v "$REF_DIR:/ref:ro" -v "$TOOLS_DIR:/tools:ro" \
    "$IMAGE" python3 /tools/triton_fill.py compile --py /ref/src --needs "/assets/needs-r$r.json" \
      --options /tools/dsv41_triton_options.json --arch 121 --have /assets/aot --out /assets/aot
done
for h in admin@192.168.100.11 spark-2b26@192.168.100.12; do
  log "syncing assets to $h"
  ssh "$h" 'mkdir -p $HOME/.cache/dsv41-tp3/assets'
  rsync -a --delete "$ASSETS_DIR/" "$h:.cache/dsv41-tp3/assets/"
done
log "world-3 assets ready ($(du -sh "$ASSETS_DIR" | cut -f1))"

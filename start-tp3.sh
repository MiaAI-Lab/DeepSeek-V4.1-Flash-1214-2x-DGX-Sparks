#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 in TP3 over three DGX Sparks through the CRS804 switch (EXPERIMENTAL).
#   rank 0: this node (cbb8, API :PORT)   rank 1: 557e   rank 2: dgx-spark-02
# Engine: recipe image + patch 0075 (world-3 serving admission). Assets/Engram per rank for world 3.
# Usage: ./start-tp3.sh [stop]        env: COMM_BACKEND=nccl|roce (default nccl), VISION=0|1 (default 0)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export COMM_BACKEND="${COMM_BACKEND:-nccl}" VISION="${VISION:-0}"
# PARALLEL=16 + SESSION_SLOTS=1 (2026-12-19): seats = 16 (info.lanes=slots, TF_DSV41_SLOTS), misma memoria
# activa (79.5 GB) que con 8. Bench t=512 (v9 f6062c5d): k=8 ~178-189 tok/s (igual que PARALLEL=8: mismos 8 lanes
# por raid, k_codo=8). La ganancia es concurrencia: 2 usuarios x k=8 corren a la vez (~95-100 tok/s c/u,
# agg ~190) vs PARALLEL=8 que comparten 8 sillas (agg ~112, el 2o raid queda hambriento).
# SESSION_SLOTS=1: sin el, >1 slot apaga sessions (prefix reuse) en cuda_model.zig:403.
export PARALLEL="${PARALLEL:-16}" SESSION_SLOTS="${SESSION_SLOTS:-1}"
source ./scripts/config.sh

H=("" "${WORKER1_TP3:-admin@192.168.100.11}" "${WORKER2_TP3:-spark-2b26@192.168.100.12}")
MDIR=("$MODEL_DIR" "/home/admin/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw" "/home/spark-2b26/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw")
CR='$HOME/.cache/dsv41-tp3'
ENG_DIR="engram-tp3"            # under CACHE_ROOT on every node: engram-tp3/ holds that rank's r<k>of3 files
DEV=enp1s0f1np1; HCAS=rocep1s0f1,roceP2p1s0f1; GID=3
MASTER_IP=192.168.100.10
ssh_w() { local i=$1; shift; ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "${H[$i]}" "$@"; }

stop_all() {
  for i in 2 1; do ssh_w "$i" "docker rm -f $CONTAINER_NAME >/dev/null 2>&1; true" || true; done
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  log "stopped $CONTAINER_NAME on all three Sparks"
}
[[ "${1:-}" == stop ]] && { stop_all; exit 0; }

for i in 1 2; do ssh_w "$i" "docker image inspect $IMAGE >/dev/null" || die "image $IMAGE missing on ${H[$i]}"; done
docker image inspect "$IMAGE" >/dev/null || die "image $IMAGE missing here"
[[ -s "$ASSETS_DIR/aot/aot.json" && -s "$ASSETS_DIR/needs-r2.json" ]] || die "world-3 assets missing in $ASSETS_DIR (run scripts/generate_assets.sh)"
[[ -s "$CACHE_ROOT/$ENG_DIR/engram-manifest.json" ]] || die "rank 0 Engram (world 3) missing in $CACHE_ROOT/$ENG_DIR"

# shared rank secret + seccomp profile on every node
mkdir -p "$STATE_DIR" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
[[ -s "$STATE_DIR/rank-secret" ]] || ( umask 077; head -c 32 /dev/urandom | base64 > "$STATE_DIR/rank-secret" )
chmod 600 "$STATE_DIR/rank-secret"
for i in 1 2; do
  ssh_w "$i" "mkdir -p \$HOME/.local/state/dsv41-tp3 && chmod 700 \$HOME/.local/state/dsv41-tp3"
  scp -q "$STATE_DIR/rank-secret" scripts/seccomp-io-uring.json "${H[$i]}:.local/state/dsv41-tp3/"
  ssh_w "$i" "chmod 600 \$HOME/.local/state/dsv41-tp3/rank-secret"
done

stop_all
dsv41_engine_env ENGINE_ENV
ENGINE_ENV+=("TF_TP_MASTER=$MASTER_IP" "TF_TP_PORT=$MASTER_PORT" "TF_TP_DEVICE=0" "TF_RANK_SECRET_FILE=/run/secrets/rank-secret")
NCCL=("NCCL_SOCKET_IFNAME=$DEV" "NCCL_IB_HCA=$HCAS" "NCCL_IB_GID_INDEX=$GID" "NCCL_IB_QPS_PER_CONNECTION=1"
      "NCCL_IB_ROCE_VERSION_NUM=2" "NCCL_CROSS_NIC=0" "NCCL_NVLS_ENABLE=0" "NCCL_IGNORE_CPU_AFFINITY=1")
envs() { local x; for x in "$@"; do printf -- '-e %q ' "$x"; done; }
RUN_ARGS="--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband --log-driver json-file --log-opt max-size=100m --log-opt max-file=3"

for i in 2 1; do
  remote="mkdir -p $CR/prepared $CR/sessions $CR/cache && docker run -d --name $CONTAINER_NAME $RUN_ARGS \
    --security-opt seccomp=\$HOME/.local/state/dsv41-tp3/seccomp-io-uring.json \
    -v ${MDIR[$i]}:/model:ro -v $CR/$ENG_DIR:/engram:ro -v $CR/assets:/assets:ro \
    -v \$HOME/.local/state/dsv41-tp3/rank-secret:/run/secrets/rank-secret:ro \
    -v $CR/prepared:/prepared -v $CR/sessions:/sessions -v $CR/cache:/cache \
    $(envs "${ENGINE_ENV[@]}" "TF_TP_RANK=$i" "TF_TP_ROCE_HCA=$HCAS" "${NCCL[@]}") \
    $IMAGE tf-dsv41 follow /model /assets"
  log "rank $i on ${H[$i]}"
  ssh_w "$i" "$remote" >/dev/null || die "could not start rank $i on ${H[$i]}"
done

SERVE=(tensorfold-dsv41 serve /model --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
       --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
here=(docker run -d --name "$CONTAINER_NAME" $RUN_ARGS --security-opt "seccomp=$PWD/scripts/seccomp-io-uring.json"
      -v "$MODEL_DIR:/model:ro" -v "$CACHE_ROOT/$ENG_DIR:/engram:ro" -v "$ASSETS_DIR:/assets:ro"
      -v "$STATE_DIR/rank-secret:/run/secrets/rank-secret:ro"
      -v "$PREPARED_DIR:/prepared" -v "$SESSIONS_DIR:/sessions" -v "$RUNTIME_CACHE_DIR:/cache")
for x in "${ENGINE_ENV[@]}" "TF_TP_RANK=0" "TF_TP_ROCE_HCA=$HCAS" "${NCCL[@]}"; do here+=(-e "$x"); done
here+=("$IMAGE" "${SERVE[@]}")
log "rank 0 here: ${SERVE[*]}"
"${here[@]}" >/dev/null

log "loading (~66 GiB per Spark); waiting for http://127.0.0.1:$PORT"
for _ in $(seq 1 240); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null && { log "API up"; exit 0; }
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]] || { docker logs --tail 30 "$CONTAINER_NAME" 2>&1; die "rank 0 exited"; }
  for i in 1 2; do
    [[ "$(ssh_w "$i" docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]] || { ssh_w "$i" docker logs --tail 30 "$CONTAINER_NAME" 2>&1; die "rank $i exited"; }
  done
  sleep 10
done
die "timeout waiting for the API"

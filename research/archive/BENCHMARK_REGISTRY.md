> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Hardware-Variation Benchmark Registry (`2× NVIDIA DGX Spark` / GB10 `sm_121`)

> **Canonical Registry:** Single source of truth for hardware, firmware, driver, kernel, NVMe, ConnectX-7 RoCE fabric, unified memory, container, and calibration variations across benchmark runs on 2× NVIDIA DGX Spark (`GB10`, `sm_121`) TensorFold clusters (and future Spark pairs, BIOS/VBIOS/HCA updates, or driver/kernel upgrades).
>
> **Status:** Seeded `2026-12-25` from live dual-Spark hardware fingerprint (`spark-pair-01` = `spark0` + `spark1`) and verified `v1.6.1` / PR `#316`, `#331`, `#334`, `#338`, `#339`, `#341` receipts. Append-only ledger — never overwrite historical rows; supersede with a new `Run ID` or `HW Profile`.

---

## 1. Purpose & Comparability / Rejection Rules

On unified-memory Grace+Blackwell (`GB10`) pairs, small changes in host state — an untrimmed DRAM-less TLC NVMe, a silent `.env` default, a stale calibration JSON, asymmetric ConnectX-7 ports, or thermal/memory pressure — routinely shift latency by `10×–100×` more than kernel optimizations (`0.5%–15%`). This registry enforces audit-grade provenance so every A/B result can be trusted across PRs, weeks, and clusters.

### 1.1 Non-Comparability Rules

Two benchmark runs are **strictly non-comparable** (must not be pooled or diffed directly, unless that exact field is the isolated variable under test) if **any** of the following differ on **either** rank (`rank 0` head or `rank 1` worker):

| Dimension | Exact Field(s) Checked | Why It Breaks Comparability |
|---|---|---|
| **GPU Driver / VBIOS** | `driver_version`, `vbios_version` | Changes PTX JIT codegen, CUDA graph launch overhead, power/clock curves, and unified-memory page migration. |
| **OS / Kernel** | `uname -rv`, `/etc/os-release`, CPU governor, THP mode | Alters `io_uring`, NVMe block scheduling, SMMU/TLB mapping, and Grace CPU thread latency. |
| **ConnectX-7 Fabric** | HCA model, HCA FW (`ibstat`), active link rate (`200 GbE` vs degraded), MTU, GID index, PFC/ECN/DSCP | Changes TP2 allreduce tail latency and RoCE mailbox vs NCCL crossover. |
| **Container / Image Digest** | `image_hash` (`scripts/config.sh:83-89`), Docker image `sha256` ID on **both** ranks, `TF_REF`, `BASE_IMAGE`, `nvcc --version` | Guarantees identical AOT cubins, `tp_mailbox.fatbin`, CUDA toolkit, NCCL version, and patch set on both ranks. |
| **Calibration Identity** | Active `/cache/calib/calib-*.json` `meta.shape.id` (`calibConfigId`) and `cached` vs `measured` values in boot log | Different verify cost curves (e.g., cached `63.075 ms` vs fresh `60.858 ms` at `R=16`) shift DSpark speculative draft depth `K` and change `DRAFTS=1` greedy outputs. |
| **NVMe Trim & Free-Space State** | Backing NVMe model/FW, root `/` & `$SESSIONS_DIR` free GiB, `fstrim` state, orphaned `<compat>/rank*` folders | DRAM-less TLC NVMe (`Phison PS5027-E27T`) collapses from `4.5 GB/s` to `35–150 MB/s` when `/` fills or SLC cache exhausts (`10×–100×` cliff on `W6`/`W8` and session saves). |
| **Warmup & Workload Order** | Leg ordering (`ABBA` / `AABB`), preceding gate runs, workload list (`--workloads`), prompt `--salt` | Process-global speculative state (`Depth.cal`, `Depth.sampled_cal`, `Depth.agg`, `SibCal`, adaptive bypass) decays at `0.97/round` and leaks request-order state across workloads under `DRAFTS=1`. |
| **Effective Serving Environment** | Full allowlisted `TF_*`, `NCCL_*`, `MALLOC_*` from `docker inspect` on **both** ranks | Unrecorded `.env` flags (`PF_MOE_FP8=1`, `NCCL_PASSTHROUGH=1`, `GRAPHS_MAX`, `PREFILL_DECODE_ROWS`) silently confound runs. |

### 1.2 Hard Rejection Criteria (Automatic `REJECTED` Verdict)

A run **must be rejected** (logged in §4 with `Verdict = REJECTED (<reason>)` for institutional memory, never cited as PR evidence) if **any** of the following occur on **either** Spark:

1. **Thermal or Power Throttling:** Non-idle bits set in `nvidia-smi --query-gpu=clocks_event_reasons.active` (e.g., `HW Thermal Slowdown`, `SW Thermal Slowdown`, `HW Power Brake Slowdown`) during the run, or sustained SM clock drop below steady-state baseline accompanied by rising `/sys/class/thermal/thermal_zone*/temp`.
2. **New RoCE / Fabric Errors:** Any positive delta (`post - pre > 0`) in link/RDMA error, pause/PFC, ECN/CNP, out-of-buffer, or retransmit counters (`ethtool -S` `rx_out_of_buffer`/`oob`/`cnp`/`retrans`, `/sys/class/infiniband/*/ports/*/{counters,hw_counters}/*`, `rdma statistic show`).
3. **Foreign Requests During Run:** `foreign > 0` reported by `tools/ab_bench.py` or `bench_patches.py`.
   - *Harness Pitfall Note:* Always insert `sleep 2` after preceding gate scripts (`exact.py` / `needle.py`) and ensure the harness window starts strictly after (`t_start = int(time.time()) + 1`, not `- 1`) so trailing gate log lines do not create false-positive `foreign=1..3` counts.
4. **Unsettled Peer NVMe Writes:** Pre-run `/proc/diskstats` or `iostat` shows active background flush/compaction, or a session-cache benchmark (`W6`/`W8`) omits `--peer-shell 'ssh <spark1-ip>'` (leaving rank 1's NVMe writes unmeasured).
5. **Memory Floor Breach (`MemAvailable < 5.5 GiB`):** Post-`needle.py` (or post-run) `MemAvailable < 5.5 GiB` on **either** rank (`spark0` or `spark1`), or sustained `some`/`full` memory PSI spikes in `/proc/pressure/memory`, or new GPU ECC/page-retirement events.
6. **Silent `scripts/config.sh:530-532` Default Injection:** When testing upstream or clean `#316` baselines from this repo's `scripts/config.sh`, lines `530-532` **silently inject three local defaults when unset**:
   - `TF_DSV41_SESSION_ASYNC=1` (`scripts/config.sh:530`)
   - `TF_DSV41_DSPARK_INT4_HEAD=1` (`scripts/config.sh:531`)
   - `TF_DSV41_L2PF_EXPERTS=64` (`scripts/config.sh:532`)
   Any baseline run that did not explicitly audit `docker inspect` / `docker exec ... env` on **both** ranks and account for these three knobs is **rejected as confounded**.
7. **Conflicting Exactness / Precision Knobs:** Any run claiming bit-exactness while `TF_DSV41_PF_MOE_FP8=1` (or unisolated FP32 math rewrites) is active must be marked `CONFOUNDED` and cannot be merged as a bit-exact speedup.

### 1.3 Weekly Fixed-Control Drift Tracking Rule

- **Cadence:** Run a fixed control benchmark **once per week** (and immediately after any OS/kernel update, NVIDIA driver upgrade, VBIOS/HCA FW flash, or `fstrim`/storage maintenance) on the active production/baseline image.
- **Control Workload:** Standardized 2-leg (`A/A`) `tools/ab_bench.py run` (`--workloads W1,W2,W3,W6,W8 --peer-shell 'ssh <spark1-ip>' --salt weekly-ctrl-v1`) preceded by `collect_hw_profile.sh --phase pre` and followed by `collect_hw_profile.sh --phase post` + `tools/needle.py` `MemAvailable` check.
- **Drift Gate:** Every feature PR's A/B delta is evaluated against **that week's control** and **same-day ABBA interleaved legs**. If the weekly control drifts `> 2×` the established `A/A` noise floor (`> 1.1%` on cold 100K prefill or `> 0.6%` on `W1/1 ms/rd`), freeze feature benchmarking until the hardware/OS/storage root cause is identified and registered as a new `HW-YYYY-MM-DD-*` profile.

---

## 2. Hardware Profile Schema & Copy-Pasteable Dual-Spark Collection Script

### 2.1 Unified Hardware Variation Profile Schema (JSON / YAML)

Store one pre-run (`hw_pre.json`) and one post-run (`hw_post.json`) snapshot alongside every raw benchmark artifact directory. Store GB10 `[N/A]` `nvidia-smi` fields **literally as `"[N/A]"`** (never coerce to `0` or `null`). Redact hardware serial numbers, IB GUIDs, MAC addresses, and all auth/rank secrets.

```yaml
schema_version: 1
hw_profile_id: "HW-2026-12-25-SPARK01"      # HW-YYYY-MM-DD-<CLUSTER>[-<VARIANT>]
run_id: "RUN-2026-12-25-EXAMPLE"
phase: "pre"                                # "pre" | "post"
captured_utc: "2026-12-25T18:00:00Z"
cluster_alias: "spark-pair-01"
ranks:
  - rank: 0                                 # 0 = head (<spark0-ip>), 1 = worker (<spark1-ip>)
    ip: "<spark0-ip>"
    hostname: "spark0"
    platform:
      product_name: "NVIDIA DGX Spark"
      bios_version: "<dmidecode -s bios-version>"
      os_pretty_name: "<PRETTY_NAME from /etc/os-release>"
      kernel_release: "6.17.0-1018-nvidia"
      kernel_version: "<uname -v>"
      page_size_bytes: 4096
    cpu_and_memory:
      cpu_topology: "20 cores (10x Cortex-X925 + 10x Cortex-A725, 1 thread/core)"
      scaling_governor: "<cpu0 scaling_governor>"
      mem_total_kib: 0
      mem_available_kib: 0
      swap_total_kib: 0
      swap_free_kib: 0
      dirty_kib: 0
      writeback_kib: 0
      anon_huge_pages_kib: 0
      thp_enabled: "<[always] madvise never>"
      psi_cpu: "<cat /proc/pressure/cpu>"
      psi_memory: "<cat /proc/pressure/memory>"
      psi_io: "<cat /proc/pressure/io>"
      spark_attic_status: "<parsed /run/spark-attic/status.json or null>"
    gpu:
      name: "NVIDIA GB10"
      arch: "sm_121"
      sm_count: 48
      max_smem_per_block_optin_bytes: 101376
      unified_memory_spec: "128 GB LPDDR5X @ 273 GB/s"
      driver_version: "580.159.03"
      vbios_version: "9A.0B.2D.00.00"
      pstate: "<P0..P8>"
      clocks_current_graphics_mhz: "<int or [N/A]>"
      clocks_max_sm_mhz: "3003"
      clocks_current_memory_mhz: "<int or [N/A]>"
      clocks_max_memory_mhz: "[N/A]"        # GB10 literal [N/A]
      memory_total_mib: "[N/A]"             # GB10 literal [N/A]
      power_draw_w: "<float or [N/A]>"
      power_limit_w: "[N/A]"                # GB10 literal [N/A]
      temperature_gpu_c: "<int>"
      clocks_event_reasons_active: "<bitmask / string>"
      thermal_zones_mc: {}                  # thermal_zone* -> millidegrees C
      ecc_and_page_retirement: "<summary or [N/A]>"
    nvme:
      root_fs_dev: "/dev/nvme0n1p2"
      block_dev: "/dev/nvme0n1"
      ctrl_dev: "/dev/nvme0"
      model: "Phison PS5027-E27T PCIe4 NVMe Controller (DRAM-less, rev 01)"
      firmware_rev: "<nvme id-ctrl fr>"
      fs_type: "ext4"
      root_total_gib: 916
      root_free_gib: 139
      root_used_pct: 85
      sessions_dir_free_gib: 139
      orphan_session_dirs: []               # du -sh $SESSIONS_DIR/*
      apst_state: "<nvme get-feature -f 0x0c or unavailable>"
      smart_temperature_c: 0
      smart_percentage_used: 0
      smart_data_units_written: 0
      smart_thermal_mgmt_t1_count: 0
      smart_thermal_mgmt_t2_count: 0
      diskstats_line: "<raw /proc/diskstats for nvme0n1>"
      fstrim_timer_last_trigger: "<systemctl show fstrim.timer>"
    fabric_roce:
      hcas:
        - ca_name: "rocep1s0f0"             # auto-discovered via ibstat / rdma link
          model: "MT4129 (ConnectX-7 MT2910)"
          fw_version: "28.45.4028"
          ports:
            - port: 1
              state: "Active"
              physical_state: "LinkUp"
              rate: "200 Gb/sec (2X NDR)"
              link_layer: "Ethernet"
              netdev: "enp1s0f0np0"
              mtu: 4200
              gid_index_rocev2: 3
      ethtool_error_counters: {}            # rx_out_of_buffer, oob, pause, pfc, cnp, retrans
      rdma_hw_counters: {}                  # /sys/class/infiniband/*/ports/*/{counters,hw_counters}/*
    software_and_container:
      docker_version: "<server version>"
      container_name: "dsv41-1017-exl3-tf"
      image_tag: "tensorfold-dsv41:dsv41-mul1-tp2-<image_hash>"
      image_id: "sha256:<full digest>"
      shm_size_bytes: 0
      tf_ref: "83b5b7f186570f74066f31454b43f499d54a8628"
      patch_set_hash: "<image_hash from scripts/config.sh:83-89>"
      nvcc_version: "<docker exec ... nvcc --version>"
      zig_version: "<zig version or image ZIG_VERSION>"
      env_allowlisted: {}                   # sorted ^(TF_|NCCL_|MALLOC_|CUDA_VERSION|NCCL_VERSION) with secrets redacted
      calib_config_id: "<calib-zig-<hex>.json meta.shape.id>"
      calib_mode: "cached"                  # "cached" | "measured"
      rank0_log_stats:                      # rank 0 only (null on rank 1)
        refused_kernels_count: 7            # stock #316 emits 7 expected GM_GU3 K2∈{3,4,5,6,7,8,10} boot info lines
        refused_kernels_lines: []
        graph_evictions_count: 0
        graph_evictions_lines: []
```

### 2.2 Copy-Pasteable Dual-Spark Hardware Telemetry Script (`collect_hw_profile.sh`)

Save as `/tmp/collect_hw_profile.sh` (or paste directly into a `bash` shell on `<spark0-ip>` / workstation with key-based SSH to both Sparks). It:
- Captures both `<spark0-ip>` (`rank 0`) and `<spark1-ip>` (`rank 1`) in one run (`--phase pre` and `--phase post`).
- Auto-resolves the backing NVMe device (`findmnt` + `lsblk`) and all active RoCE/Ethernet interfaces (`ibstat` + `rdma link`).
- Records GB10 `[N/A]` `nvidia-smi` fields **literally**.
- Redacts serial numbers, InfiniBand GUIDs, MAC addresses, and secret environment variables (`*SECRET*`, `*TOKEN*`, `*KEY*`, `*PASS*`, `NCCL_PASSTHROUGH`).

```bash
#!/usr/bin/env bash
# collect_hw_profile.sh — Capture audit-grade pre/post hardware telemetry from both DGX Sparks.
# Usage:
#   bash collect_hw_profile.sh --phase pre  --out /tmp/bench-run-01 --hw-id HW-2026-12-25-SPARK01
#   bash collect_hw_profile.sh --phase post --out /tmp/bench-run-01 --hw-id HW-2026-12-25-SPARK01
set -euo pipefail

HEAD_HOST="${HEAD_HOST:-<spark0-ip>}"
WORKER_HOST="${WORKER_HOST:-<spark1-ip>}"
CONTAINER="${CONTAINER:-dsv41-1017-exl3-tf}"
SESSIONS_DIR="${SESSIONS_DIR:-$HOME/.cache/dsv41-tensorfold/sessions}"
PHASE="pre"
OUT_DIR="/tmp/hw-profile-$(date -u +%Y%m%dT%H%M%SZ)"
HW_ID="HW-$(date -u +%Y-%m-%d)-SPARK01"
RUN_ID="RUN-$(date -u +%Y-%m-%d-%H%M%S)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)     PHASE="$2"; shift 2 ;;
    --out)       OUT_DIR="$2"; shift 2 ;;
    --hw-id)     HW_ID="$2"; shift 2 ;;
    --run-id)    RUN_ID="$2"; shift 2 ;;
    --head)      HEAD_HOST="$2"; shift 2 ;;
    --worker)    WORKER_HOST="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --sessions)  SESSIONS_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"

# Remote probe executed on each Spark via bash -c (safe on fish/zsh login shells).
read -r -d '' REMOTE_PROBE <<'EOF' || true
set -uo pipefail
RANK="$1"; IP="$2"; CONTAINER="$3"; SESSIONS_DIR="$4"

# Redact MACs, IB GUIDs (0x...16 hex or colon-separated 8-byte), serials, and secrets.
redact() {
  sed -E \
    -e 's/([0-9a-fA-F]{2}:){7}[0-9a-fA-F]{2}/<REDACTED_GUID>/g' \
    -e 's/([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}/<REDACTED_MAC>/g' \
    -e 's/(System image GUID|Node GUID|Port GUID|Serial Number|UUID|Board Serial|sn[[:space:]]*:[[:space:]]*)[[:space:]]*:?[[:space:]]*[^,[:space:]"\}]+/\1: <REDACTED>/Ig'
}

# Resolve backing NVMe partition -> parent block device -> controller (/dev/nvme0).
ROOT_SRC="$(findmnt -no SOURCE / 2>/dev/null || echo unknown)"
BLK_NAME="$(lsblk -no PKNAME "$ROOT_SRC" 2>/dev/null | head -n1 || true)"
BLK_DEV="${BLK_NAME:+/dev/$BLK_NAME}"
[[ -n "$BLK_DEV" ]] || BLK_DEV="$ROOT_SRC"
CTRL_DEV="$(echo "$BLK_DEV" | sed -E 's/n[0-9]+(p[0-9]+)?$//')"

echo "=== IDENTITY ==="
echo "utc=$(date -u +%FT%TZ)"
echo "rank=$RANK ip=$IP hostname=$(hostname -s)"
echo "uname=$(uname -a)"
grep -E '^(PRETTY_NAME|VERSION_ID|BUILD_ID)=' /etc/os-release 2>/dev/null || true
echo "pagesize=$(getconf PAGESIZE)"
(sudo -n dmidecode -t system -t bios 2>/dev/null || echo "dmidecode=unavailable_without_sudo") | redact

echo "=== CPU_MEMORY_PSI_ATTIC ==="
lscpu | grep -E 'Architecture|Model name|CPU\(s\)|Thread|Core|Socket|NUMA' || true
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo N/A)"
echo "thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo N/A)"
grep -E '^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapTotal|SwapFree|Dirty|Writeback|AnonHugePages|HugePages_)' /proc/meminfo
for p in cpu memory io; do echo "psi_$p=$(tr '\n' ' ' < /proc/pressure/$p 2>/dev/null || echo N/A)"; done
echo "spark_attic=$(cat /run/spark-attic/status.json 2>/dev/null || echo unavailable)"

echo "=== GPU_THERMALS ==="
# Record GB10 [N/A] fields literally — never coerce or drop them.
nvidia-smi --query-gpu=timestamp,name,driver_version,vbios_version,pstate,clocks.current.graphics,clocks.max.sm,clocks.current.memory,clocks.max.mem,memory.total,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active --format=csv 2>/dev/null || echo "nvidia_smi=failed"
nvidia-smi -q -d ECC,PAGE_RETIREMENT 2>/dev/null | grep -E 'ECC|Retired|Pending|Remapped' | head -n 30 || true
for z in /sys/class/thermal/thermal_zone*; do
  [[ -r "$z/temp" ]] && echo "$(basename "$z")($(cat "$z/type" 2>/dev/null || echo ?))=$(cat "$z/temp")"
done

echo "=== NVME_STORAGE ==="
echo "root_src=$ROOT_SRC blk_dev=$BLK_DEV ctrl_dev=$CTRL_DEV"
lsblk -o NAME,MODEL,REV,SIZE,FSTYPE,MOUNTPOINTS "$BLK_DEV" 2>/dev/null || true
df -BG / "$SESSIONS_DIR" 2>/dev/null || df -BG /
echo "session_dirs:"
du -sh "$SESSIONS_DIR"/* 2>/dev/null || echo "none_or_absent"
grep -w "$(basename "$BLK_DEV")" /proc/diskstats 2>/dev/null || true
systemctl show fstrim.timer -p ActiveState -p LastTriggerUSec -p NextElapseUSecRealtime --no-pager 2>/dev/null || true
(sudo -n nvme id-ctrl "$CTRL_DEV" 2>/dev/null | grep -E '^(mn|fr|vid|ssvid)[[:space:]]*:' || echo "nvme_id_ctrl=unavailable") | redact
(sudo -n nvme smart-log "$BLK_DEV" -o json 2>/dev/null || echo '{"smart_log":"unavailable_without_sudo"}') | redact
sudo -n nvme get-feature "$CTRL_DEV" -f 0x0c -H 2>/dev/null | head -n 10 || echo "nvme_apst=unavailable"

echo "=== FABRIC_ROCE ==="
(ibstat 2>/dev/null || echo "ibstat=unavailable") | redact
(rdma link show 2>/dev/null || echo "rdma_link=unavailable") | redact
(rdma statistic show 2>/dev/null || echo "rdma_stat=unavailable") | redact
# Auto-discover active netdevs mapped to InfiniBand/RoCE HCAs.
for ibdir in /sys/class/infiniband/*; do
  [[ -d "$ibdir" ]] || continue
  ca="$(basename "$ibdir")"
  echo "--- HCA $ca ---"
  for pdir in "$ibdir"/ports/*; do
    [[ -d "$pdir" ]] || continue
    echo "port=$(basename "$pdir") state=$(cat "$pdir/state" 2>/dev/null) rate=$(cat "$pdir/rate" 2>/dev/null)"
    grep -H . "$pdir"/counters/* "$pdir"/hw_counters/* 2>/dev/null | grep -E '(err|drop|cnp|ecn|out_of|retrans|nak|rnr|timeout|pause|pfc|rx_write|tx_write)' || true
  done
  for nd in "$ibdir"/device/net/*; do
    [[ -d "$nd" ]] || continue
    ifn="$(basename "$nd")"
    echo "netdev=$ifn mtu=$(cat "$nd/mtu" 2>/dev/null) operstate=$(cat "$nd/operstate" 2>/dev/null)"
    ethtool -i "$ifn" 2>/dev/null | grep -E 'driver|version|firmware-version' || true
    ethtool -S "$ifn" 2>/dev/null | grep -iE 'rx_out_of_buffer|oob|pause|pfc|cnp|ecn|retrans|err|drop|disc' | grep -v ': 0$' || true
  done
done

echo "=== CONTAINER_SOFTWARE_CALIB ==="
docker version --format 'docker_server={{.Server.Version}}' 2>/dev/null || true
if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  docker inspect --format 'image_tag={{.Config.Image}} image_id={{.Image}} started={{.State.StartedAt}} shm_bytes={{.HostConfig.ShmSize}}' "$CONTAINER"
  echo "--- env_allowlisted (redacted) ---"
  docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER" \
    | grep -E '^(TF_|NCCL_|MALLOC_|CUDA_VERSION|NCCL_VERSION|ZIG_VERSION|HF_HUB_OFFLINE)' \
    | sed -E 's/^([^=]*(SECRET|TOKEN|KEY|PASS|PASSTHROUGH)[^=]*)=.*/\1=<REDACTED>/' \
    | sort
  docker exec "$CONTAINER" /usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -n 2 || echo "nvcc=absent_in_container"
  if [[ "$RANK" == "0" ]]; then
    echo "--- rank0_boot_and_graph_telemetry ---"
    docker logs "$CONTAINER" 2>&1 | grep -E 'draft costs:|refused|evicted|row graphs:' | tail -n 40 || true
  fi
else
  echo "container=$CONTAINER status=not_running"
fi
EOF

run_on_spark() {
  local host="$1" rank="$2" out_txt="$3"
  local local_ips
  local_ips="$(hostname -I 2>/dev/null || true)"
  if [[ " $local_ips " == *" $host "* || "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
    bash -c "$REMOTE_PROBE" _ "$rank" "$host" "$CONTAINER" "$SESSIONS_DIR" > "$out_txt"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "bash -s -- $(printf '%q ' "$rank" "$host" "$CONTAINER" "$SESSIONS_DIR")" \
      <<< "$REMOTE_PROBE" > "$out_txt"
  fi
}

echo "[collect_hw_profile] HW_ID=$HW_ID RUN_ID=$RUN_ID PHASE=$PHASE"
run_on_spark "$HEAD_HOST"   0 "$OUT_DIR/hw_${PHASE}_rank0.txt"
run_on_spark "$WORKER_HOST" 1 "$OUT_DIR/hw_${PHASE}_rank1.txt"

# Also emit a machine-readable JSON manifest indexing both rank captures + metadata.
python3 - "$OUT_DIR" "$HW_ID" "$RUN_ID" "$PHASE" "$HEAD_HOST" "$WORKER_HOST" "$CONTAINER" <<'PY'
import json, pathlib, sys, time
out_dir, hw_id, run_id, phase, head, worker, container = sys.argv[1:8]
p = pathlib.Path(out_dir)
manifest = {
    "schema_version": 1,
    "hw_profile_id": hw_id,
    "run_id": run_id,
    "phase": phase,
    "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "container": container,
    "ranks": {
        "0": {"ip": head,   "raw_capture": (p / f"hw_{phase}_rank0.txt").read_text()},
        "1": {"ip": worker, "raw_capture": (p / f"hw_{phase}_rank1.txt").read_text()},
    },
}
(p / f"hw_{phase}.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"[collect_hw_profile] Wrote {p / f'hw_{phase}.json'}")
PY
```

### 2.3 Canonical Benchmark & Gate Execution Commands

Run all commands from the repo root against the head Spark (`<spark0-ip>:8888`, or `http://127.0.0.1:8888` when run on `spark0`). Always capture `collect_hw_profile.sh --phase pre` before starting and `--phase post` after finishing, and insert `sleep 2` between gate runs and timed benchmark legs so trailing gate logs never trigger `foreign > 0`.

#### A. Correctness & Bit-Exactness Gates (`DRAFTS=0` and `DRAFTS=1`)

```bash
# 1. Bit-exactness (record baseline once per mode, then compare candidate with --like)
# With DRAFTS=0 (restart cluster with DRAFTS=0 ./start.sh):
python3 -I tools/exact.py record  --out /tmp/exact-base-d0.json --label base-d0 --drafts off --url http://127.0.0.1:8888
python3 -I tools/exact.py record  --out /tmp/exact-cand-d0.json --label cand-d0 --drafts off --like /tmp/exact-base-d0.json --url http://127.0.0.1:8888
python3 -I tools/exact.py compare /tmp/exact-base-d0.json /tmp/exact-cand-d0.json

# With DRAFTS=1 (restart cluster with DRAFTS=1 ./start.sh; confirm identical calibConfigId!):
python3 -I tools/exact.py record  --out /tmp/exact-base-d1.json --label base-d1 --drafts on --url http://127.0.0.1:8888
python3 -I tools/exact.py record  --out /tmp/exact-cand-d1.json --label cand-d1 --drafts on --like /tmp/exact-base-d1.json --url http://127.0.0.1:8888
python3 -I tools/exact.py compare /tmp/exact-base-d1.json /tmp/exact-cand-d1.json

# 2. End-to-end multimodal / concurrency / greedy parity gate
python3 -I tools/validate.py http://127.0.0.1:8888 --save /tmp/validate-d0.json
# After switching to DRAFTS=1 (or candidate image):
python3 -I tools/validate.py http://127.0.0.1:8888 --compare /tmp/validate-d0.json

# 3. Typed JSON-array tool-call schema check
python3 -I tools/toolcheck.py

# 4. ~195K needle-in-a-haystack + mandatory MemAvailable >= 5.5 GiB check on BOTH ranks
python3 -I tools/needle.py post-gate 248000
grep -E 'MemAvailable' /proc/meminfo
ssh <spark1-ip> "grep -E 'MemAvailable' /proc/meminfo"
```

#### B. Interleaved 4-Start ABBA Benchmark (`tools/ab_bench.py`)

```bash
# Always pass --container AND --peer-shell so both Sparks' NVMe writes and foreign requests are audited.
sleep 2
python3 -I tools/ab_bench.py run \
  --url http://127.0.0.1:8888 \
  --label a1 \
  --container dsv41-1017-exl3-tf \
  --peer-shell "ssh <spark1-ip>" \
  --workloads W1,W2,W3,W6,W8 \
  --out /tmp/ab-run/a1.json

# Repeat after full restarts in interleaved ABBA order: a1 -> b1 -> b2 -> a2
python3 -I tools/ab_bench.py compare \
  --a /tmp/ab-run/a1.json /tmp/ab-run/a2.json \
  --b /tmp/ab-run/b1.json /tmp/ab-run/b2.json \
  --json /tmp/ab-run/compare.json
```

#### C. Targeted Patch-Campaign Benchmark (`bench_patches.py`)

Used for `JC` (JSON-copy), `GM` (grammar), `C4`/`C6` (4- and 6-stream copy/prose), and `top_k` draft-retention A/Bs (campaign harness at `/tmp/dsv41-up/bench_patches.py`):

```bash
# Isolate workloads when testing DRAFTS=1 grammar or calibrated drafter paths (prevents Depth.cal cross-workload drift).
sleep 2
python3 -I /tmp/dsv41-up/bench_patches.py run \
  --url http://127.0.0.1:8888 \
  --container dsv41-1017-exl3-tf \
  --label cand-1-p4-d1 \
  --workloads C4 \
  --reps 5 \
  --salt fixed-exact-v1 \
  --out /tmp/up-run/bench-cand-1-p4-d1.json

# Compare 4-start ABBA legs:
python3 -I /tmp/dsv41-up/bench_patches.py compare \
  --a /tmp/up-run/bench-base-1-p4-d1.json /tmp/up-run/bench-base-2-p4-d1.json \
  --b /tmp/up-run/bench-cand-1-p4-d1.json /tmp/up-run/bench-cand-2-p4-d1.json
```

---

## 3. Registered Hardware Variation Profiles

### 3.1 Profile Index

| HW Profile ID | Registered (UTC) | Cluster Alias | Ranks (Head / Worker) | Driver / VBIOS / Kernel | NVMe Model & Free Space (R0 / R1) | RoCE Fabric (HCA / FW / Active Ports) | Notes & Known Variations |
|---|---|---|---|---|---|---|---|
| **`HW-2026-12-25-SPARK01`** | `2026-12-25` | `spark-pair-01` | `spark0` (`<spark0-ip>`) / `spark1` (`<spark1-ip>`) | `580.159.03` / `9A.0B.2D.00.00` / `6.17.0-1018-nvidia` | Phison `PS5027-E27T` PCIe4 DRAM-less TLC (`916 GiB` `/dev/nvme0n1p2`): `139 GiB` free (`85%` used) / `151 GiB` free (`83%` used), trimmed | `2×` dual-port ConnectX-7 (`MT2910`/`MT4129`), FW `28.45.4028`, **asymmetric active ports**: R0 `Port 1 Active 200 GbE` (`Port 2 Down 40G`); R1 `Port 1 Down 40G` (`Port 2 Active 200 GbE`) | **Seed Baseline Cluster.** Healthy post-`fstrim` NVMe (`4.2–4.9 GB/s`). GB10 `nvidia-smi` reports `memory.total`, `clocks.max.mem`, `power.limit` as `[N/A]`. |
| **`HW-2026-12-22-SPARK01-SSD-FULL`** | `2026-12-22` | `spark-pair-01` | `spark0` (`<spark0-ip>`) / `spark1` (`<spark1-ip>`) | Same physical pair (`spark-pair-01`) | Phison `PS5027-E27T` DRAM-less TLC: `/` filled to **`~100%` (`0 GiB` free)**, zero trimmed blocks left | Same ConnectX-7 fabric | **Degraded Storage Variation (Hazard Baseline).** Orphaned `<compat>/rank*` session folders exhausted SLC cache + trimmed blocks; sustained writes collapsed **`4.5 GB/s → 35–150 MB/s`**. Restored to `HW-2026-12-25-SPARK01` healthy state via cleanup + `sudo fstrim -v /` on both ranks. |

### 3.2 Detailed Seed Profile: `HW-2026-12-25-SPARK01` (`spark-pair-01`)

| Component | Head (`rank 0`, `<spark0-ip>`) | Worker (`rank 1`, `<spark1-ip>`) | Symmetry / Hazard Flag |
|---|---|---|---|
| **Hostname** | `spark0` | `spark1` | Nominal |
| **Kernel** | `6.17.0-1018-nvidia` | `6.17.0-1018-nvidia` | Symmetric |
| **CPU (Grace)** | `20 cores` (`10× Cortex-X925 + 10× Cortex-A725`, 1 thread/core) | `20 cores` (`10× Cortex-X925 + 10× Cortex-A725`, 1 thread/core) | Symmetric |
| **GPU** | `NVIDIA GB10` (`sm_121`, `48 SMs`, `101,376 B` max SMEM, unified `128 GB` LPDDR5X @ `273 GB/s`) | `NVIDIA GB10` (`sm_121`, `48 SMs`, `101,376 B` max SMEM, unified `128 GB` LPDDR5X @ `273 GB/s`) | Symmetric |
| **Driver / VBIOS** | `580.159.03` / `9A.0B.2D.00.00` | `580.159.03` / `9A.0B.2D.00.00` | Symmetric |
| **Clocks / Limits (`nvidia-smi`)** | Max SM `3003 MHz`; `memory.total=[N/A]`, `clocks.max.mem=[N/A]`, `power.limit=[N/A]` | Max SM `3003 MHz`; `memory.total=[N/A]`, `clocks.max.mem=[N/A]`, `power.limit=[N/A]` | **Record `[N/A]` literally** |
| **NVMe Controller** | `Phison PS5027-E27T PCIe4 NVMe Controller (DRAM-less, rev 01)` | `Phison PS5027-E27T PCIe4 NVMe Controller (DRAM-less, rev 01)` | **HAZARD: DRAM-less TLC** (see §3.3) |
| **Root FS (`/`)** | `/dev/nvme0n1p2` (`916 GiB`), **`139 GiB` free (`85%` used)** | `/dev/nvme0n1p2` (`916 GiB`), **`151 GiB` free (`83%` used)** | Healthy (`>= 50–100 GiB` free) |
| **RoCE NICs** | `2×` dual-port Mellanox ConnectX-7 `MT2910 / MT4129`, FW `28.45.4028` | `2×` dual-port Mellanox ConnectX-7 `MT4129`, FW `28.45.4028` | Symmetric FW |
| **Active CX-7 Ports** | **`Port 1 Active 200 GbE Ethernet`**, `Port 2 Down 40G` | `Port 1 Down 40G`, **`Port 2 Active 200 GbE Ethernet`** | **ASYMMETRIC ACTIVE PORT** (never hardcode `port 1` or fixed `enp*` names across ranks!) |

### 3.3 Documented Hardware Hazards

1. **Phison `PS5027-E27T` DRAM-less TLC NVMe Write Cliff:**
   - The stock DGX Spark NVMe (`Phison PS5027-E27T`, rev `01`) has **no DRAM FTL cache** and relies heavily on pseudo-SLC write buffering plus trimmed free erase blocks.
   - When `/` approaches full capacity (as happened on `2026-12-22` from orphaned `<compat>/rank*` session folders across image upgrades) or the SLC cache exhausts, sustained random/session writes collapse by **`30×–130×`** (`4.5 GB/s → 35–150 MB/s`), causing lone small-prompt TTFT spikes up to `9,406 ms` (`36%` of turns `> 1 s` slow above `256K` ctx).
   - **Mandatory Pre-Benchmark Hygiene:** Maintain **`>= 50–100 GiB` free** on `/` on **both** Sparks (`SESSION_DISK_FLOOR_GIB` + pruning old `<compat>/rank*` folders), and run `sudo fstrim -v /` on both nodes before storage/session benchmarks (`W6`/`W8`) to maintain `4.2–4.9 GB/s` sustained writes.
2. **Asymmetric ConnectX-7 Active Port Topology (`spark0` Port 1 vs `spark1` Port 2):**
   - On `spark-pair-01`, the 200 GbE DAC/transceiver links land on **Port 1** on head (`spark0`) and **Port 2** on worker (`spark1`). Any collection script, `ethtool -S` counter check, or `rdma` diagnostic **must** auto-discover active HCAs/ports/netdevs per rank (as in `collect_hw_profile.sh`) rather than assuming `Port 1` or identical interface names on both Sparks.
3. **GB10 `nvidia-smi` `[N/A]` Fields:**
   - Because GB10 uses unified LPDDR5X shared coherently with Grace over NVLink-C2C, `nvidia-smi` reports `memory.total`, `clocks.max.mem`, and `power.limit` as `[N/A]`. Always store `[N/A]` literally and track real memory headroom via `/proc/meminfo` (`MemAvailable`, `AnonHugePages`, `Dirty`) and `/run/spark-attic/status.json`.

---

## 4. Master Benchmark Run Registry (Append-Only Ledger)

> **Ledger Policy:** Append new rows at the bottom. Never edit or delete prior rows; if a later audit discovers a confounder, append an erratum row or update `Verdict` with an explicit audit pointer.

| Run ID | Date (UTC) | HW Profile | Engine Base + PR / Patch | Image Hash | Calib ID | Arm / Env | Design (Starts/Order) | Key Metrics (100K Cold, W1/1, W1/2, C4/Copy, TTFT, Evict) | Exactness (D=0 / D=1) | MemAvail (R0/R1) | Raw Artifact Path | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `RUN-2026-12-22-SSD-COLLAPSE` | `2026-12-22` | `HW-2026-12-22-SPARK01-SSD-FULL` → `HW-2026-12-25-SPARK01` | Pre-`v1.5.2` prod (pre-`0152` disk-floor / pre-`fstrim` vs post-`fstrim`) | prod (`.int0135` era) | N/A (storage var) | `/` ~100% full, untrimmed vs freed + `sudo fstrim -v /` on both Sparks | Before/after storage intervention | NVMe sustained write: **`35–150 MB/s → 4.2–4.9 GB/s`**; worst small-prompt probe TTFT: **`9,406 → 868 ms`** (`-90.8%`); 200K healthy sync evict `~450–500 ms` | N/A (HW storage variation) | Disk `~0 GiB` → `>100 GiB` free | `docs/research/2026-12-22_repo_review_and_experiment_plan.md` (§7.1–7.2) | **HW VARIATION CONFIRMED** (Phison E27T DRAM-less TLC trim cliff) |
| `RUN-2026-12-24-AB-PERF-V161` | `2026-12-24` | `HW-2026-12-25-SPARK01` | Arm A: `v1.5.2` prod `.int0154` (`26b09c92165e`) vs Arm B: `integrate/perf-v1.6.1` (`9c2abfd6b6f2`, `0136`–`0160`) | `26b09c92165e` vs `9c2abfd6b6f2` | Both cached (`SLOTS=6`) | `SLOTS=6`, `PF_MOE_FP8=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256`; diffs: A `NCCL_PASSTHROUGH=1`, `ENGRAM_CACHE=1468006`, `DENSE_PDL=0` vs B `NCCL_PROTO=Simple`, `NCCL_BUFFSIZE=2M`, `SESSION_ASYNC=1` | 4-start ABBA (`a1, b1, b2, a2`) | Cold 100K: **`3,234 vs 3,196 tok/s`** (`-1.16%`, `A/A=0.52%`); W1/1: `33.34 vs 34.26 ms/rd` (`+2.76%`); W1/2: `43.43 vs 44.96 ms/rd` (`+3.52%`); W3 `100K+500`: `520.5 vs 511.3 ms`; W8 200K evict: `603.1 vs 609.0 ms` | N/A (both arms had `PF_MOE_FP8=1` & `0155`+`0156`) | Recorded in `a1..b2` | `docs/research/ab-perf-v1.6.1/{a1,a2,b1,b2,compare}.json` | **BASELINE REFERENCE / DISQUALIFIED FOR PR EVIDENCE** (multi-knob diff; `A/A=0.52%` noise floor reference) |
| `RUN-2026-12-25-BASE-316` | `2026-12-25` | `HW-2026-12-25-SPARK01` | Upstream `v1.6.1` + PR `#316` (`937dbe8`) stock baseline + overnight `p1-base` | `30d4ab4b63af` | `a614c9208d9134e6` (`P=4,D=1`) / `ceb0c98b0d4dfa04` (`D=0`) / `69b45383b0ee3b08` (`P=6,D=1`) | Recipe defaults (`PARALLEL=4`, `GRAPHS_MAX=24`, `PROGRAMS_MAX=64`, `DRAFTS=1`, `PF_MOE_FP8=0`) | 4–6 starts (`base1..6` + overnight `p1-base`) | Overnight `p1-base`: Cold 100K **`2,859 tok/s`**, W1/1 **`37.31 ms/rd`**, W1/2 **`47.46 ms/rd`** (`base1..4`: `2,844–2,854 tok/s`, W1/1 `37.34–37.87 ms/rd`, W1/2 `47.77–48.88 ms/rd`, C4/copy `177.07 ms/rd`) | **`23/23` (`D=0`) / `23/23` (`D=1`)** (reference) | **`7.3 / 8.0 GiB`** | `engine/spark_diagnostics.txt` + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` | **ACCEPTED — CANONICAL `#316` BASELINE** |
| `RUN-2026-12-25-PR331` | `2026-12-25` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#331`** (`0146`–`0147` tokenizer chat memo + `replySpans` opener cache) | `#316 + 0146..0147` | `a614c9208d9134e6` (unchanged) | Recipe defaults (`PARALLEL=4`, `DRAFTS=1` & `DRAFTS=0` gate) | 4-start ABBA (`s1, t1, t2, s2`) | Follow-up TTFT: `100K+500` **`718 → 509 ms` (`-29%`)**; `200K+500` **`864 → 615 ms` (`-29%`)**; `400K+500` **`1,342 → 736 ms` (`-45%`**, CI `-47..-44%`, `A/A=1%`); `400K+4000` `3,556 → 2,967 ms` (`-17%`) | **`23/23` (`D=0`) / `23/23` (`D=1`)** | `>= 5.5 GiB` (pass) | `continue.md` (§1) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (§2.5) | **ACCEPTED — OPEN PR `#331`** |
| `RUN-2026-12-25-PR334` | `2026-12-25` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#334`** (`0148` `takeDevice` `top_k` 1..64 draft retention; `4f20587`) | `#316 + 0148` | `a614c9208d9134e6` (unchanged) | Recipe defaults (`PARALLEL=4`, `top_k=20`, `DRAFTS=1`) | 4-start AABB (`base3, base4, topk1, topk2`) | W1/1 (`top_k=20`): **`37.8 → 34.3 ms/rd` (`-9.3%`)** (`54.9 → 60.1 tok/s`); W1/2: `48.2 → 43.8 ms/rd` (`-8.8%`), total tok/s **`81.8 → 88.9` (`+8.7%`)**; `foreign=0` | **`23/23` (`D=0`) / `23/23` (`D=1`)** + `28/28` seeded `top_k` parity | `>= 5.5 GiB` (pass) | `engine/spark_diagnostics.txt` (§2) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (§2.3) | **ACCEPTED — OPEN PR `#334`** (Closes `#335`) |
| `RUN-2026-12-25-PR338` | `2026-12-25` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#338`** (`0150` `JsonCopy` shadow lookup proposer; `7da0cf0`) | `#316 + 0150` | `a614c9208d9134e6` (unchanged) | Recipe defaults (`PARALLEL=4`, `DRAFTS=1`, `bench_patches.py --workloads JC`) | 4-start ABBA (`base1, jc1, jc2, base2`) | JSON-escaped copy tok/s: **`+38.1%` greedy** (`131.5 → 181.6 tok/s`), **`+39.0%` sampled**, **`+22.3%` long JSON copy**; plain-code control **`+0.0%`** | **`23/23` (`D=0`) / `23/23` (`D=1`)** + `20/20` identical replies (`D=0` & `D=1`) + `toolcheck`/`needle` | `>= 5.5 GiB` (pass) | `continue.md` (§1) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (§2.2) | **ACCEPTED — OPEN PR `#338`** |
| `RUN-2026-12-25-PR339` | `2026-12-25` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#339`** (`0151` `lin2` `M=17..64` multi-tile; `cba10ee`) | `#316 + 0151` | `7c7035e32624e4ea` (`P=4` pre-`cba10ee`); `a614c9208d9134e6` post-`cba10ee` | Recipe defaults (`PARALLEL=4` & `PARALLEL=6`, `bench_patches.py --workloads C4,C6`) | 4-start ABBA (`P=4` & `P=6`) | **`C4/copy`: `177.07 → 154.60–162.01 ms/rd`** (mean `158.5 ms/rd`, **`-10.5%`**), **`+16.6%` tok/s** (`323.1 → 376.9`); **`C6/copy`: `274.5 → 261.1 ms/rd` (`-5.1%`)**; prose flat (`72.8 vs 72.9 ms/rd`) | **`23/23` (`D=0`)** + **`20/20` `C4/copy` & `30/30` `C6/copy` parity** (`D=1` live transcript pending post-`cba10ee`) | `>= 5.5 GiB` (pass) | `engine/spark_diagnostics.txt` (§4–5) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (§2.1) | **ACCEPTED — OPEN PR `#339`** (`calibConfigId` bump removed in `cba10ee`) |
| `RUN-2026-12-25-PR341` | `2026-12-25` | Host CPU + `nvcc -arch=sm_121` *(live Spark smoke optional)* | `#316` (`937dbe8`) + **PR `#341`** (`0152`–`0155`: `/sessions` floor, PTX MCM fix, `prompt_memo` under `VISION=1`, `runFinals` billing + `PREFILL_OWE_ALONE=0`) | `#316 + 0152..0155` | N/A (host + `nvcc` build gate) | Bit-exact resilience & bugfix bundle (`SESSION_DISK_FLOOR_GIB`, `PREFILL_OWE_ALONE=0`) | Host test suites + `nvcc` AOT compile | `test-sessions` `61/61`, `test-server-cpu` `~2800/2800`, `test-dsv41-kv` `65/65`, `test-kv-pool` `149/149`, `test-dsv41-env-host` `32/32`, `test_scripts.py` `209/209`, `nvcc -arch=sm_121` OK | Host bit-exact *(optional live Spark `23/23` + `W10` follow-up)* | N/A (host gate) | `continue.md` (§1) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (§2.2–2.6) | **HOST-VERIFIED — OPEN PR `#341`** |
| `RUN-2026-12-25-SET1-PROBE` | `2026-12-25` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + `k-set` env bundle | `30d4ab4b63af` | `5b37efb55f4476d7` (measured) | `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1 PF_WS_SHARE=1 PF_OVERLAP=2 PF_OVERLAP_SITE=1 COEF_LATE=1 MHC_PROJ_MIN_ROWS=2 L2PF_O_NO_IX=1 GRAPHS_MAX=96 PROGRAMS_MAX=256` | Single probe leg (`set1`) vs `base1..4` | Cold 100K: **`3,177 tok/s`** (`+11.5%` vs `2,850` base); W1/1: `37.9 ms/rd`; W1/2: `47.6 ms/rd` | **`9/23` (`D=1`) — MISMATCH** | `>= 5.5 GiB` | `engine/spark_diagnostics.txt` (§2, §5) + `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md` (line 675) | **`CONFOUNDED: PF_MOE_FP8=1`** (superseded by isolated `RUN-2026-12-26-*` probes below) |
| `RUN-2026-12-26-PHASE1-KSET` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) isolated `k-set` probes (`PF_OVERLAP=2`, `PF_ROUTER_TC=1`, `GRAPHS_MAX=96`) | `30d4ab4b63af` | `a614c9208d9134e6` | Matched `k-base` (`PF_MOE_FP8=0`, `PF_WS_SHARE=0`): `p1-base`, `p1-ovl` (`PF_OVERLAP=2 PF_OVERLAP_SITE=1`), `p1-ovl-rtc` (`+ PF_ROUTER_TC=1`), `p1-g96` (`GRAPHS_MAX=96 PROGRAMS_MAX=256`) | Single-boot isolation probes (`W1` + `exact.py` + `needle.py`) | Cold 100K: `p1-base` **`2,859`** → `p1-ovl` **`2,878`** (`+0.66%`, noise) → `p1-ovl-rtc` **`2,990`** (**`+4.58%`**); `p1-g96`: `2,860` (`needle.py` `194,871 tok` `CORRECT`, `0` evictions vs `107–117` full-cache captures at `24`) | `p1-ovl`: **`39/39` (`D=1`)**; `p1-ovl-rtc`: **MISMATCH (`28/39` `D=1`, `26/39` `D=0`)** | `p1-base 7.3/8.0`, `p1-ovl 7.0/7.0`, `p1-g96 7.6/7.8 GiB` | `<spark0-ip>:~/pr-v1.6.1/overnight/phase1.log` | **`PF_OVERLAP=2` ALONE NO-GO (`+0.66%`); `PF_ROUTER_TC=1` NON-BIT-EXACT (FIXED IN PR `#343`)** |
| `RUN-2026-12-26-PR339-V2` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#339`** (`cba10ee`, without `calibConfigId` bump) | `cb58e1ed195e` | `a614c9208d9134e6` (unchanged) | Matched `k-base` (`PARALLEL=4`, `DRAFTS=1` & `DRAFTS=0`) | Live Spark parity verification (`134/134` AOT both ranks) | Exact parity closure on `cba10ee` image (perf already proven in `RUN-2026-12-25-PR339`) | **`39/39` (`D=1`) / `23/23` det (`D=0`)** | `9.4 / 9.9 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/overnight/exact-cmp-lin2v2-d{1,0}.log` | **ACCEPTED — PR `#339` PARITY CLOSED** |
| `RUN-2026-12-26-GRAPHS96-ABBA` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) `GRAPHS_MAX=24/PROGRAMS_MAX=64` vs `96/256` | `30d4ab4b63af` | `a614c9208d9134e6` | Matched `k-base` (`PARALLEL=4`, `DRAFTS=1`, `W1,W2` `100K,200K`) | 4-start ABBA (`ga1, gb1, gb2, ga2`) | Cold 100K: `2,854 vs 2,856` (`+0.1%`); W1/1: `37.45 vs 37.67 ms` (`+0.6%`); W1/2: `48.06 vs 48.54 ms` (`+1.0%`); W2/1 TTFT: `20.26 vs 20.27 s` (`+0.1%`); `0/15` metrics better (`evict48`: `69` → `0`) | Bit-exact (same binary) | `7.4/7.5` vs `7.1/6.8`, `7.2/6.6 GiB` (`-0.3..-0.9 GiB`) | `<spark0-ip>:~/pr-v1.6.1/overnight/compare-graphs96.txt` | **NO-GO FOR DEFAULT** (zero speed gain, costs `0.3–0.9 GiB` RAM) |
| `RUN-2026-12-26-DSTOPP-PROBE` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + `TF_DSV41_DS_EXPERT_TOPP=0.85` | `30d4ab4b63af` | `a614c9208d9134e6` | Matched `k-base` (`PARALLEL=4`, `DRAFTS=1`, `W1`) | Single probe leg (`p2-dstopp`) | Cold 100K: `2,860 tok/s`; W1/1: `38.02 ms/rd` (vs `37.31` base); W1/2: `47.59 ms/rd` (vs `47.46` base) | Lossless target distribution | `7.6 / 7.2 GiB` | `<spark0-ip>:~/pr-v1.6.1/overnight/phase2.log` | **NO-GO** (flat / slightly slower at 1–2 streams) |
| `RUN-2026-12-26-PR341-LIVE` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#341`** (`0152`–`0155`, `ec5806e`) | `e34b9956c24e` | `a614c9208d9134e6` | Matched `k-base`/`k-ov` (`PARALLEL=4`, `VISION_ON_WORKER=1`, `PREFILL_OWE_ALONE=0` verified in env) | Full live Spark smoke + `W10` (`134/134` AOT both ranks) | `validate.py` PASS (`text/thinking/tool/image/video/long`); `toolcheck.py` PASS; `needle.py` `194,871 tok` `CORRECT`; **`W10/reader`: `41.13 s` (`40.87–41.36 s` vs `43.11 s` with `owe_alone=1`)**, `W10/joined`: `3,072 ms`; `VISION=1` text multi-turn `cached_tokens=2016` | **`23/23` det (`D=1`, intra-run fails `4→1`) / `23/23` det (`D=0`)** | `7.2 / 6.2 GiB` (`D=1` post-needle), `10.3 / 11.0 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/overnight/phase{3,4}.log` | **ACCEPTED — PR `#341` LIVE SPARK VERIFICATION CLOSED** |
| `RUN-2026-12-26-PDR1024-ABBA` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316 + #341` `PREFILL_DECODE_ROWS=512` vs `1024` (+ `768/256/0.35` probe) | `e34b9956c24e` | `a614c9208d9134e6` | Matched `k-base`/`k-ov` (`PARALLEL=4`, `DRAFTS=1`, `W2,W7`) | 4-start ABBA (`pdr512_1, pdr1024_1, pdr1024_2, pdr512_2`) + `pdr768` probe | `512→1024`: **`W2/1 TTFT 20.18→17.38 s (-13.9%)`**, **`W2/3 TTFT 21.06→17.73 s (-15.8%)`**, **`W7/turn TTFT 1,643→1,172 ms (-28.7%)`**, BUT **`W2/1 max pause 310.8→535.2 ms (+72.2%)`**, **`W7 writer tok/s 19.36→11.71 (-39.5%)`**, **`W7 share 39.5%→25.9% (-34.4%)`**; `768+SHARE=0.35`: W7 share `107.5%` / `W2/1 TTFT 25.57 s` | Bit-exact (same binary) | `6.2–7.0 / 6.9–7.3 GiB` | `<spark0-ip>:~/pr-v1.6.1/overnight/compare-pdr1024.txt` | **KEEP `512` DEFAULT; `1024` OPT-IN ONLY** (confirmed TTFT vs writer-pause/share trade-off) |
| `RUN-2026-12-26-PR344-SESSASYNC` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#344`** (`0156`–`0157` single-thread restore-priority `SESSION_ASYNC` + `#316` `findInside` guard) | `cde7b0707c66` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `DRAFTS=1`, `TF_DSV41_SESSION_ASYNC=0` vs `1`, `W8`, `--peer-shell`) | 4-start ABBA (`sa0_1, sa1_1, sa1_2, sa0_2`) + `exact.py` (`134/134` AOT) | **`W8/other first token ms`: `724.3 → 715.9 ms` (`-1.2%`, 95% CI `[-2.0%, -0.8%]`, `A/A=0.2%`, `n=144/144`, `better`)**; eviction tail max **`815.3/815.2 → 746.4/735.9 ms` (`-9.1%`, `-74 ms`)**; **`W8/200K+500 evicted`: `931.3 → 916.6 ms`** (**0 HOL stalls**, max `942 ms` vs `964 ms`) | **`23/23` det (`D=1`)** + `66/66` `test-sessions` | `6.8–7.3 / 7.4–8.1 GiB` | `<spark0-ip>:~/pr-v1.6.1/overnight/compare-sessasync.txt` | **ACCEPTED — OPEN PR `#344`** |
| `RUN-2026-12-26-PR343-ROUTER` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` (`937dbe8`) + **PR `#343`** (`0156` `tf_dsv41_router_gemm_exact` bit-exact tiled router GEMM) | `d9440511e523` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `DRAFTS=1`, `TF_DSV41_ROUTER_EXACT=0` vs `1`, `W1` `100K`) | Same-binary 4-start ABBA (`re0_1, re1_1, re1_2, re0_2`) + `exact.py` (`D=1` & `D=0`, `134/134` AOT) | **`cold read tok/s, 100K`: `2,858 → 2,916 tok/s` (`+2.0%`, 95% CI `[+1.7%, +2.6%]`, `A/A=0.1%`, `n=4/4`, `better`)**; `W1/1 first token ms`: `484.0 → 459.5 ms` (`-5.1%`); `W1/1 ms/rd`: `37.64 → 37.64` (`-0.0%`); `128` regs, `0` spills, `0 B` extra VRAM | **`23/23` det (`D=1`) / `23/23` det (`D=0`) — 0-ULP BIT-EXACT** | `7.2 / 7.0 GiB` (`D=1`), `11.1 / 10.7 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/overnight/compare-router-exact.txt` | **ACCEPTED — OPEN PR `#343`** |
| `RUN-2026-12-26-STEP0-RECAL` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `#316` + **PR `#339`** (`cba10ee`) same-day `D=0` ref & fresh `RUNTIME_CACHE_DIR` recalibration | `cb58e1ed195e` | fresh vs `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `C4,C6`) | Same-day stock `D=0` ref + `oldcal` vs `freshcal` | **`C4/copy`: `344.75 → 380.43 tok/s` (`+10.4%`, `BETTER`)**; **`C6/copy`: `174.45 → 138.60 ms/rd` (`-20.5%`)**; `C4/prose_greedy`: `136.66 → 129.68` (`-5.1%`) | **`23/23` det (`D=0` vs same-day stock)** (`det23_mis=0`) | `10.0 / 10.2 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/next_sprint/run.log` | **CONFIRMS `#339` `cba10ee` NO-BUMP CHOICE** (recalib boosts copy `+10.4%` but shifts prose `-5.1%` & `D=1` hashes) |
| `RUN-2026-12-26-WP01-ABBA` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `sprint_compute` **`WP-01`** (`TF_DSV41_LIN2_LINEAR_M64=0` vs `1`, `lm_head` `M=33..64`) | `a4cda96d60d0` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `ROUTER_EXACT=1`, `C4,C6`) | Same-binary 4-start ABBA (`wp01a_1, b_1, b_2, a_2`) + `exact.py` (`D=1` & `D=0`) | Single leg looked `+3.0%` C4 / `-7.2%` C6, but 4-start ABBA: `C4/copy` `156.63 → 163.72 ms/rd` (`+4.5%`, `A/A=5.4%`, `noise`), `C6/copy` `156.42 → 164.04 ms/rd` (`+4.9%`, `A/A=8.9%`, `noise`) | **`23/23` det (`D=1` & `D=0`) — 0-ULP BIT-EXACT** | `7.1–7.6 / 7.0–7.6 GiB` (`D=1`), `10.8 / 11.3 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/next_sprint/step4.log` | **NO-GO (FALSIFIED BY 4-START ABBA)** (`247–252` reg occupancy penalty offsets weight reuse) |
| `RUN-2026-12-26-WP02-WP04` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `sprint_compute` **`WP-02`** (`X3LD_EPI_MT2=1`) & **`WP-04`** (`SLOT_CAL=1`) | `a4cda96d60d0` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `ROUTER_EXACT=1`, `C4,C6` & mixed 1g+1s) | Isolated screening legs (`WP-02`, `WP-01+02+23E` fresh calib, `WP-04`) | `WP-02`: `C4/prose_greedy +4.7%` (`136.45→142.84`), `C4/C6 copy` flat (`+0.1..0.2%`); `WP-04`: mixed greedy `43.07→42.09 tok/s` (`-2.3%`), sampled `38.93→39.55` (`+1.6%`) | `WP-02`: **`23/23` det (`D=1`)**; `WP-04`: `det23_mis=6` (different `K`) | `7.3 / 7.1–7.5 GiB` | `<spark0-ip>:~/pr-v1.6.1/next_sprint/run.log` | **`WP-04` NO-GO; `WP-02` FLAT ON COPY** (only `C4/prose_greedy` moved in 1 leg) |
| `RUN-2026-12-26-WP23D-FP16Y` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `sprint_compute` **`WP-23D`** (`TF_DSV41_PF_MOE_FP16_Y=0` vs `1` on FP16 `x3gm3`) | `a4cda96d60d0` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `ROUTER_EXACT=1`, `W1` `100K`) | Same-binary 4-start ABBA (`fp16y0_1, 1_1, 1_2, 0_2`) + `exact.py` (`D=1` & `D=0`) | **`cold read tok/s, 100K`: `2,913 → 2,970 tok/s` (`+2.0%`, 95% CI `[+1.6%, +2.3%]`, `A/A=0.2%`, `better` — `+4.0%` over `#316`)**; `W1/1` `+1.1%` noise | **NOT BIT-EXACT** (`det23_mis=18` `D=1`, `15` `D=0`) | `6.8–7.5 / 7.8–8.0 GiB` (`D=1`), `10.9 / 10.9 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/next_sprint/compare-fp16y.txt` | **OPT-IN ONLY — NOT DEFAULT** (real `+2.0%` cold prefill win, but FP16 `y` rounding drifts greedy outputs) |
| `RUN-2026-12-26-STEP3-SESS` | `2026-12-26` | `HW-2026-12-25-SPARK01` | `sprint_session` (`#344` `D=0`, **`WP-06`** `KV_STAGING_RING`, **`WP-08`** `PARTIAL_RESTORE`, **`WP-05`** `CED_SAVE_TURN`, **`WP-07B/22`** `INDEX_U16_TOPK`) | `5c28dcaa5a0c` | `a614c9208d9134e6` | Matched `k-ov` (`PARALLEL=4`, `W8`, `W3`, `needle.py`, `250K/360K` decode) | Live screening + `#344`/`WP-07` `D=0` exactness (`134/134` AOT) | **`#344` `D=0`**: **`39/39` ALL-CASE BIT-EXACT**; `WP-06`: `W8/evicted 928.0→927.1 ms` (`-0.1%`, NVMe read is only ~20 ms); `WP-07B/22`: `needle.py` `194,871 tok` `CORRECT` (`75.8 s`), `250K/360K` `R=1` flat (`100.38→100.47 s`, `62.03→62.02 s`); `WP-05`: OpenAI clients strip `<think>` so turn-2 hits user-turn end (`cached=98320`, `0.813 vs 0.811 s`) | `#344 D=0`: **`39/39`**; `WP-07`: **`23/23` (`D=1` & `D=0`)**; `WP-05`: `det23_mis=2` | `7.0–8.5 / 7.2–8.4 GiB` (`D=1`), `10.3–11.0 / 10.6–10.7 GiB` (`D=0`) | `<spark0-ip>:~/pr-v1.6.1/next_sprint/{run,step4}.log` | **`#344` `D=0` CLOSED (`39/39`); `WP-06`/`WP-05` NO-GO; `WP-07B/22` 0-ULP SAFE (ONLY NEEDED ABOVE `R=16 × 350K`)** |
| `RUN-2026-12-27-UNMASK` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Zero-rebuild unmasking on `sprint_session` (`5c28dcaa5a0c`) & `sprint_compute` (`a4cda96d60d0`): `WP-07B/22` `C=4@365K`, `WP-05` non-thinking, `WP-23E` (`L2PF_O_NO_IX=1`), `WP-23D` `BF16_Y`+quality, `WP-04` `JC→prose` `@P=6` | `5c28dcaa5a0c` / `a4cda96d60d0` | `a614c9208d9134e6` | Fixed SSE timer, `enable_thinking=False`, `L2PF_O_NO_IX=1`, `PF_MOE_BF16_Y=1`, `PARALLEL=6` | Targeted unmasking probes + `validate.py`/`toolcheck.py`/`needle.py` | `WP-07B/22` `C=4@365K`: `116.49→116.61 tok/s` (`+0.1%`, flat); `WP-05` non-thinking: `1.141→1.144 s` (flat); `WP-23E`: `W1/1 37.65→38.33/38.63 ms` (slower); `WP-04` `JC→prose @P=6`: `60.44→58.99 tok/s` (`-2.4%`); **`WP-23D` `BF16_Y=1`**: **100K cold `2,968 tok/s` (`+2.0%`), `needle` `72.53 s` (`-3.2%`), `FP16_Y` `needle` `72.13 s` (`-3.8%`)**, both PASS `text/thinking/tool/image/video/long/toolcheck/needle` | `BF16_Y`: `det23_mis=19` (opt-in non-bit-exact; `validate` passed all functional checks, failed `conc==solo` `3/8`) | `7.0–8.4 / 6.3–8.4 GiB` | `<spark0-ip>:~/pr-v1.6.1/unmask/{unmask,unmask_p2}.log` | **`WP-07B/22`, `WP-05`, `WP-23E`, `WP-04` ALL DEFINITIVE NO-GO; `WP-23D` `BF16_Y`/`FP16_Y` PROVEN SAFE OPT-IN (`+2.0%` 100K / `-3.5%` 195K)** |
| `RUN-2026-12-27-RC8PR-P6` | `2026-12-27` | `HW-2026-12-25-SPARK01` | **Integrated 8-PR Release Candidate (`rc_8pr`)**: `#316 + #331 + #334 + #338 + #339 + #341 + #342 + #343 + #344` (`0146`–`0158`) | `44f5e7f96d3a` | `S=6` / `D=0` | Production-matched `PARALLEL=6, VISION=1, SESSION_ASYNC=1, ROUTER_EXACT=1, PREFILL_OWE_ALONE=0` (+ live `SESSION_DISK_FLOOR_GIB=99999` stress) | Full integrated RC validation (`134/134` AOT, `235/235` `test_scripts.py`, `2,600+` Zig host tests) | **`W1/1`: `34.43 ms/rd` (`-8.5%` vs `#316`)**, **`W1/2`: `44.80 ms/rd` (`-6.5%`)**, **`100K cold`: `2,909 tok/s` (`+1.8%`)**, **`JC/json_greedy`: `179.37 tok/s`**, **`C6/copy @P=6`: `254.35 ms/rd` (`307.02 tok/s`)**, **`W8/other`: `716.2 ms` (`max 728.6`)**, `W8/100K evicted`: `541 ms`, `W10/reader`: `40.84 s`, `needle`: `194,871 tok` `CORRECT` (`73.55 s`), `toolcheck`: PASS, **`SESSION_DISK_FLOOR_GIB=99999` under `SESSION_ASYNC=1`: `6/6` HTTP 200** | **`23/23` det (`D=0` vs same-day stock)** (`det23_mis=0`) | `6.4–7.4 / 5.9–7.2 GiB` (`D=1` `P=6`), `11.2 / 10.5 GiB` (`D=0`), `8.2 / 8.2 GiB` (disk-floor) | `<spark0-ip>:~/pr-v1.6.1/unmask/unmask_p2.log` | **PRODUCTION-READY RC — ALL 8 PRs VERIFIED INTEGRATED AT `PARALLEL=6, VISION=1`** |
| `RUN-2026-12-27-M26-OFF` | `2026-12-27` | `HW-2026-12-25-SPARK01` | RC vs integrated, switches off | 44f5e7f96d3a vs ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 MoE FP8 off, async on | 010–040 A/B/B/A, exact then W1 24K | 34.61 → 34.73 ms/round, 2,995 → 2,983 cold | 23/23 sequential each mode, intermittent concurrent differences | 6.50 / 6.43 GiB post-timing minima | [Evidence](micro26/overnight/controls.md) | Control, no clear timing change |
| `RUN-2026-12-27-M26-WEEKLY` | `2026-12-27` | `HW-2026-12-25-SPARK01` | RC weekly-ctrl-v1 | 44f5e7f96d3a | `af16c865cd0c2fcf` fixed D1 | P6 W1/W2/W3/W6/W8 | 184wa–d, A/A then repeat | First one-writer pair +0.89%, repeat −0.22%, pooled −0.024%, cold +0.397%, 832 requests | One-writer outputs identical, concurrent validation unresolved | 5.94 / 5.84 GiB minima after needles | Evidence | Initial warning retained, no persistent step in repeat |
| `RUN-2026-12-27-M26-DECODE` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated screens 070–140 | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 one writer 24K | Single starts, exact then W1, exclude 109 and 139 | Base 34.57–34.65, X8 33.82, fill4 34.37, solo bundle 33.70 ms/round | 23/23 sequential D1, bursts varied | 5.76 / 6.46 GiB post-timing minima | Evidence | Screen only |
| `RUN-2026-12-27-M26-X8-P6` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated X8 | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 X8 off/on | 109a–d A/B/B/A, W1 | 34.46 → 33.59 ms/round, −2.5% [−3.9, −0.5] | Same seven single-writer hashes and draft counts | 6.63 / 7.25 GiB post-timing minima | Evidence | Confirmed direction, standalone gate separately |
| `RUN-2026-12-27-M26-X8-P4` | `2026-12-27` | `HW-2026-12-25-SPARK01` | #325 plus catalog at 9242fdf | 70d6b4c85b05 | `b3e947cba495fb97` fixed D1 | P4 X8 off/on, 150 MiB/rank | 142 checks, 143 A/B/B/A W1, 185 A/B/B/A W2/W10 | 38.184 → 37.336 ms/round, −2.22% [−2.76, −1.17], mixed inconclusive | Sequential 23/23 per mode, 26/39 plain, 39/39 drafted, cross-mode 9/23 | 6.14 / 6.42 GiB D1 on after needle | Evidence | Draft #349, parity open |
| `RUN-2026-12-27-M26-PREFILL` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated 150–184 | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 Triton search, dense FP8 on, MoE FP8 off | Individual screens after exact | 2,900–2,903 controls, 2,979 GM_AHEAD, 2,987 bundle | D1 sequential stable, bursts varied | 6.57 / 6.61 GiB post-timing minima | [Evidence](micro26/overnight/RESULTS.md) | Screen only |
| `RUN-2026-12-27-M26-BOUNDARY` | `2026-12-27` | `HW-2026-12-25-SPARK01` | RC short suffixes | 44f5e7f96d3a | `af16c865cd0c2fcf` fixed D1 | P6 38,336 cached | 185zz, 54 observations | 52–54 ms paired benefit at 401/417/497 | Prompt lengths deliberately changed | 7.49 / 8.02 GiB post-timing minima | [Evidence](micro26/overnight/NEW_EXPERIMENTS.md) | Diagnostic only |
| `RUN-2026-12-27-M26-SEARCH` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated #318 / #324 | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 six test cubins, restored | 184, 200, 215, 230, two cold prompts/start | 2,903 → 3,155 → 3,237 → 2,923 tokens/s | D1 39/39 search, 31/39 combination, 23/23 sequential | 6.56 / 6.66 GiB post-timing minima | Evidence | Screens only, repeat factorial comparison |
| `RUN-2026-12-27-M26-MERGE8` | `2026-12-27` | `HW-2026-12-25-SPARK01` | #316, cached merge through eight splits | 349103a1ff17 | `b3e947cba495fb97` fixed D1 | P4 both switches off/on | 186 checks, 187 A/B/B/A | 2,855.71 → 2,864.00, +0.291% [−0.067, +0.644] | 23/23 sequential each mode, 28/39 plain, 39/39 drafted | 6.27 / 6.39 GiB D1 on after needle | Evidence | Inconclusive |
| `RUN-2026-12-27-M26-MERGE32` | `2026-12-27` | `HW-2026-12-25-SPARK01` | #316 plus 0160, 0165, 0172 and 0173 | 6b33b4d6df06 | `b3e947cba495fb97` fixed D1 | P4 both switches off/on | 233 A/B/B/A, 234 checks, 254 reverse repeat | 2,855.66 → 2,865.74, +0.353% [+0.021, +0.629], W1/4 yield −3.48% | 23/23 sequential per mode. Initial 27/39 plain, 34/39 drafted. Control repeated replay failure | 6.92 / 6.29 GiB D1 on after needle | Evidence | Draft #351, repeat and review concurrency |
| `RUN-2026-12-27-M26-MULTI` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated router and attention | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 C4/C6 prose and copy | 240, 250, 260, 280 controls around two single starts | See per-arm round time and throughput | D1 comparison with same workload order in 280 | 7.14 / 7.07 GiB post-timing minima | Evidence | Screen only |
| `RUN-2026-12-27-F27-PORTS` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Collector correction for all M26 and first F27 starts | Multiple | Unchanged | Active port discovery replaces fixed connector | Corrected before S1 timing | Active worker deltas missing through A1/B1. No increases on either active side for six later starts | Serving devices unchanged | Unchanged | [Disclosure](micro26/followup/PORTS.md) | #349, #351, #355 |
| `RUN-2026-12-27-F27-COLD` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated #318 and #324 | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 search and ahead on/off | A B S H H S B A, 32 cold, 168 cached, 200 successful | 2,915.71 → 3,229.59 tokens/s (+10.765% [+10.405, +11.213]), TTFT 32.868 → 29.673 s, W1/1 63.15 → 63.09 tokens/s | Within mode 23/23 each, D0 28/39, D1 39/39 then 31/39. Across modes 9/23 each | 6.50 / 7.10 GiB timing minima | Evidence | Draft #355. Reverse pair alone +10.52% |
| `RUN-2026-12-27-F27-RECOVERY` | `2026-12-27` | `HW-2026-12-25-SPARK01` | #318 plus verification and recovery | 84df67098562 | N/A | Isolated test assets | 190-recheck, enable twice and restore | All six cubins and backup hashes matched per GPU | 111,032/111,032 lists on each rank | No serving run | Evidence | Install test only |
| `RUN-2026-12-27-F27-DEVICE` | `2026-12-27` | `HW-2026-12-25-SPARK01` | GM32, W2 combine and mHC stores | ecd828a6cd0a | N/A | Generated inputs on each SM121 separately | 700/710/720, ten alternating pairs per timed cell | Fused W2 at 2048 rows −23.82% to −25.36% duration. mHC with finish at 512 rows −2.98% / −3.40% median | 234, 216, 136 variant comparisons passed per GPU | No serving run | [Evidence](micro26/followup/PROBES.md) | Synthetic. No model throughput claim |
| `RUN-2026-12-27-F27-BOUNDARY` | `2026-12-27` | `HW-2026-12-25-SPARK01` | Integrated control with profile | ecd828a6cd0a | `af16c865cd0c2fcf` fixed D1 | P6 95,776 cached | 820, 18 primes plus 36 measurements | +400→401 saves 55.35 ms. +416→417 saves 58.75 ms. 51 small tails, 417 rows, 52.87 ms mean | Lengths changed deliberately | 7.19 / 7.24 GiB sample minima | Trace | Diagnostic only |

---

## 5. How to Append a New Run or Hardware Variation

Follow this checklist whenever adding a new benchmark run or registering a hardware/firmware/OS change in a future PR:

### 5.1 When to Register a New Hardware Profile (`§3`)
Create a new `HW-YYYY-MM-DD-<CLUSTER>[-<VARIANT>]` row in **§3.1** (and a per-rank detail table if any physical/topology parameter changed) whenever **any** of the following changes on either Spark:
- NVIDIA driver, VBIOS, CUDA base image, or Linux kernel upgrade.
- ConnectX-7 HCA firmware update, cable swap, active port change, MTU/GID/PFC reconfiguration, or degraded link rate.
- NVMe replacement, filesystem reformat, `fstrim`/degraded-storage state change, or new Spark pair (`spark-pair-02`, etc.).

### 5.2 Step-by-Step Procedure to Append a Benchmark Run (`§4`)
1. **Verify Cluster Hygiene (Pre-Run):**
   - Check `df -BG /` (`>= 50–100 GiB` free on both Sparks); prune old `<compat>/rank*` folders and run `sudo fstrim -v /` on both Sparks if `/sessions` saw heavy churn.
   - Verify `docker inspect` / container `env` on **both** ranks — explicitly check for silent `scripts/config.sh:530-532` defaults (`SESSION_ASYNC`, `DSPARK_INT4_HEAD`, `L2PF_EXPERTS`) and `PF_MOE_FP8`.
   - Record the active `calibConfigId` (`docker logs dsv41-1017-exl3-tf | grep 'draft costs:'`).
2. **Capture Pre-Run Hardware Snapshot:**
   ```bash
   bash /tmp/collect_hw_profile.sh --phase pre --out docs/research/runs/<run-slug> --hw-id <HW-ID> --run-id <RUN-ID>
   ```
3. **Run Gates & Interleaved ABBA Benchmark:**
   - Run `exact.py` (`DRAFTS=0` & `DRAFTS=1`), `validate.py`, `toolcheck.py`, and `needle.py` (confirm `MemAvailable >= 5.5 GiB` on **both** ranks).
   - `sleep 2`, then execute a 4-start interleaved ABBA (`a1 -> b1 -> b2 -> a2`) with `tools/ab_bench.py run --container ... --peer-shell 'ssh <spark1-ip>'` (and/or `bench_patches.py` with isolated `--workloads` and fixed `--salt`).
4. **Capture Post-Run Hardware Snapshot & Audit Rejections:**
   ```bash
   bash /tmp/collect_hw_profile.sh --phase post --out docs/research/runs/<run-slug> --hw-id <HW-ID> --run-id <RUN-ID>
   ```
   - Diff `hw_pre_rank{0,1}.txt` vs `hw_post_rank{0,1}.txt`: verify **zero** thermal/power throttle events, **zero** new RoCE error/CNP/OOB/retransmit counters, `foreign == 0`, `MemAvailable >= 5.5 GiB` on both ranks, and no unexpected `rank0.log` kernel refusals (beyond stock `#316`'s 7 `GM_GU3` boot info lines) or graph evictions.
5. **Append One Row to §4 (Never Overwrite):**
   - Use `Run ID` format `RUN-YYYY-MM-DD-<SHORT-SLUG>`.
   - Link the committed raw artifact path (`compare.json`, `hw_pre.json`, `hw_post.json`) and mark `Verdict` clearly (`ACCEPTED`, `REJECTED (<reason>)`, `CONFOUNDED: <knob>`, or `WEEKLY CONTROL`).
   - Confirm no serial numbers, IB GUIDs, MAC addresses, or secrets exist in any committed telemetry file.

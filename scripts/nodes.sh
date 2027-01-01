# The two Sparks: this machine (rank 0) and WORKER (rank 1, over ssh). The link between them is found from the routes and
# subnets between them (detect_link): one direct CX7 cable, its PCIe twin as a second rail when it reaches the peer.
# Sourced by start.sh, stop.sh and prepare.sh after config.sh.
# From the node helpers of MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold (Mia's AI Lab), cut to two Sparks.

# wvar <NAME> <i>: the name of worker i's own setting: NAME for worker 1 (WORKER, FABRIC_PEER, NFS_SERVER). The helpers
# keep the GLM scripts' per-worker form; this recipe has the one worker.
wvar() { if (( $2 == 1 )); then echo "$1"; else echo "$1$2"; fi; }
wval() { local v; v=$(wvar "$1" "$2"); echo "${!v:-}"; }
worker_host() { wval WORKER "$1"; }
# The workers this start uses (1 .. TP-1), and every worker configured at all (stop.sh stops them all).
worker_ids() { seq 1 $((TP - 1)); }
configured_workers() { local i; for i in 1 2 3; do [[ -z "$(worker_host "$i")" ]] || echo "$i"; done; }

# check_workers: this recipe serves two Sparks (the dsv41 family's TP=2), and WORKER is set.
check_workers() {
  [[ "$TP" == 2 ]] || die "TP is 2 (two Sparks): the dsv41 family runs tensor-parallel over two nodes here, not $TP"
  [[ -n "$(worker_host 1)" ]] || die "WORKER is not set: put WORKER=user@<address of the second Spark> in scripts/local.sh (see scripts/local.sh.example)"
}

# DRY_RUN=1 goes on without workers it cannot reach (a fictitious WORKER): its values print as <WORKER:...>.
declare -A WORKER_DOWN=()
# worker <i> <command...>: run a command on worker i (rank i). Key-based ssh only, no prompts. The command runs under
# bash -c, not the worker's login shell: zsh (common on Sparks) aborts on unmatched globs and reads declare -f output
# differently.
worker() {
  local i=$1 cmd; shift
  [[ -z "${WORKER_DOWN[$i]:-}" ]] || return 255
  if (( $# == 1 )); then
    cmd=$1
  else
    printf -v cmd '%q ' "$@"
    cmd=${cmd% }
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "$(worker_host "$i")" "bash -c $(printf '%q' "$cmd")"
}

# save_log <dir> <rank> <container> <keep>: the container's log (stdout and stderr, with timestamps) gzipped into
# <dir>/<date>-<time>-rank<N>.log.gz before the container is removed (docker rm deletes it), keeping the newest <keep>
# of that rank; prints the file. Runs on the worker too (its definition is sent over ssh): no config.sh there.
save_log() {
  local dir=$1 rank=$2 c=$3 keep=$4 stamp f i=0
  [[ "$keep" =~ ^[0-9]+$ ]] && (( keep > 0 )) || return 0
  docker inspect "$c" >/dev/null 2>&1 || return 0
  mkdir -p "$dir" || return 1
  stamp=$(date +%Y%m%d-%H%M%S); f="$dir/$stamp-rank$rank.log.gz"
  while [[ -e "$f" ]]; do f="$dir/$stamp.$((++i))-rank$rank.log.gz"; done   # same second: still sorts as newer
  if ! docker logs --timestamps "$c" 2>&1 | gzip > "$f"; then rm -f "$f"; return 1; fi
  ls -1 "$dir"/*-rank"$rank".log.gz 2>/dev/null | { grep -vxF "$f" || true; } | LC_ALL=C sort -r | tail -n +"$keep" | xargs -r rm -f --
  echo "$f"
}
# worker_save_log <i>: the same, for rank i on worker i (into ~/.cache/dsv41-tensorfold/logs there)
worker_save_log() {
  worker "$1" "$(declare -f save_log); save_log \"\$HOME/.cache/dsv41-tensorfold/logs\" $1 '$CONTAINER_NAME' '$LOG_KEEP'"
}

need_worker() {
  local i=$1 v h
  v=$(wvar WORKER "$i"); h=$(worker_host "$i")
  [[ -n "$h" ]] || die "$v is not set: put $v=user@<worker address> in scripts/local.sh (see scripts/local.sh.example)"
  worker "$i" true 2>/dev/null && return 0
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    warn "DRY_RUN: cannot ssh to $h ($v): its values print as <$v:...>"
    WORKER_DOWN[$i]=1
    return 0
  fi
  die "cannot ssh to $h without a password: set up key-based ssh (ssh-copy-id $h)"
}
need_workers() { local i; for i in $(worker_ids); do need_worker "$i"; done; }

# Worker i's Hugging Face cache: its own HF_HOME, else ~/.cache/huggingface there. prepare.sh copies the checkpoint
# into it and start.sh mounts it into rank i. WORKER_HF_CACHE (worker 1) / WORKER_HF_CACHE<i> wins: a worker whose
# cache is not its HF_HOME (e.g. a shared models disk).
worker_hf_cache() {
  local c; c=$(wval WORKER_HF_CACHE "$1")
  if [[ -n "$c" ]]; then echo "$c"; return; fi
  [[ -z "${WORKER_DOWN[$1]:-}" ]] || { echo "<$(wvar WORKER "$1"):hf-cache>"; return 0; }
  worker "$1" 'echo "${HF_HOME:-$HOME/.cache/huggingface}"'
}

# Weights over NFS: rank i mounts the head's HF_CACHE read-only through the docker volume NFS_VOLUME on worker i, from
# nfs_server i: NFS_SERVER (worker 1) / NFS_SERVER<i>, else the head's address on that worker's link (detect_links).
# ensure_nfs_volume i creates it (or checks the one there names the same export); worker_nfs i <cmd...> runs a command
# in a throwaway container on worker i with the volume at /hf.
nfs_server() { local s; s=$(wval NFS_SERVER "$1"); echo "${s:-${LINK_HEAD_ADDR[$1]:-}}"; }
ensure_nfs_volume() {
  local i=$1 server have h
  server=$(nfs_server "$i"); h=$(worker_host "$i")
  [[ -n "$server" ]] || die "no NFS server address for $h: set $(wvar NFS_SERVER "$i") to the head's address on that worker's link"
  have=$(worker "$i" "docker volume inspect -f '{{index .Options \"device\"}} {{index .Options \"o\"}}' '$NFS_VOLUME'" 2>/dev/null || true)
  if [[ -z "$have" ]]; then
    worker "$i" "docker volume create --driver local --opt type=nfs --opt device=':$NFS_PATH' \
      --opt o='addr=$server,nfsvers=4.2,ro,nconnect=8,rsize=1048576,wsize=1048576,hard,timeo=600' '$NFS_VOLUME'" >/dev/null ||
      die "could not create the docker volume $NFS_VOLUME on $h"
  elif [[ "${have%% *}" != ":$NFS_PATH" || "$have" != *"addr=$server,"* ]]; then
    die "$h's docker volume $NFS_VOLUME is ${have%% *} from ${have#* }, not :$NFS_PATH from $server: remove it there (docker volume rm $NFS_VOLUME) or set NFS_VOLUME / NFS_PATH / $(wvar NFS_SERVER "$i")"
  fi
}
worker_nfs() { local i=$1; shift; worker "$i" "docker run --rm --entrypoint '$1' -v '$NFS_VOLUME:/hf:ro' '$IMAGE' $(printf '%q ' "${@:2}")"; }
# Check the worker's actual file view, not just a successful mount or a prepared marker.
# Also works with the documented PREPARE=0 / host-path NFS_VOLUME setup: do not create a volume here.
worker_files_check() {
  local i=$1 out
  if out=$(worker_nfs "$i" sh -ec '
    for f in "$@"; do
      if [ ! -f "$f" ] || [ ! -r "$f" ] || [ ! -s "$f" ]; then
        echo "Missing, empty or unreadable on worker: $f" >&2
        exit 1
      fi
    done
  ' sh "$(model_in_container)/config.json" "/hf/$KIT_SUB/kit/MANIFEST" "/hf/$DATA_SUB/dsv41_token_map.json" 2>&1); then
    return 0
  fi
  printf '%s\n' "$out" >&2
  die "$(worker_host "$i") cannot read the model/kit through $NFS_VOLUME (NFS :$NFS_PATH from $(nfs_server "$i")). Check the actual NFSv4 root, stale file handles and competing host/container NFS servers (README: NFS); for a host-path mount check that worker's local files. No ranks were launched by this check"
}

# link_info <peer address>: this node's side of the link to <peer>: "<address> <netdev> <rdma device> <gid index>".
# The netdev and source address come from the route to the peer; the RDMA device from sysfs; the GID index is the
# RoCE v2 entry that holds this node's IPv4 address (an all-zero or v1 entry makes NCCL fail about a minute in).
link_info() {
  local peer=$1 route dev src hca idx type gid want
  route=$(ip -o -4 route get "$peer" 2>/dev/null) || return 1
  dev=$(sed -n 's/.* dev \([^ ]*\).*/\1/p' <<<"$route")
  src=$(sed -n 's/.* src \([^ ]*\).*/\1/p' <<<"$route")
  hca=$(ls /sys/class/net/"$dev"/device/infiniband 2>/dev/null | head -1)
  idx=""
  if [[ -n "$hca" ]]; then
    want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"$src"))
    for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
      gid=$(cat "$f" 2>/dev/null) || continue
      [[ "$gid" == "$want" ]] || continue
      type=$(cat /sys/class/infiniband/"$hca"/ports/1/gid_attrs/types/"${f##*/}" 2>/dev/null)
      [[ "$type" == *"v2"* ]] && { idx=${f##*/}; break; }
    done
  fi
  echo "$src $dev ${hca:--} ${idx:--}"
}

# rails <netdev> <gid index>: the RoCE devices this node can run the link on - the link's own device first, then every
# other RoCE device whose RoCE v2 IPv4 GID sits at the same index: one on the link's subnet (a second CX7 port, when it
# is up and addressed there), and the second PCIe link of the same QSFP port (a DGX Spark's "twin", which lives in its
# own subnet, so the subnet scan below cannot see it).
rails() {
  local dev=$1 gid=$2 net cidr hcas other ip idx
  cidr=$(ip -o -4 addr show dev "$dev" | awk '{print $4}' | head -1)
  net=$(python3 -c "import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).network)" "$cidr")
  hcas=$(ls /sys/class/net/"$dev"/device/infiniband | head -1)
  for n in /sys/class/net/*; do
    other=${n##*/}
    [[ "$other" == "$dev" || ! -d $n/device/infiniband || "$(cat $n/operstate 2>/dev/null)" != up ]] && continue
    ip=$(ip -o -4 addr show dev "$other" | awk '{print $4}' | head -1)
    [[ -n "$ip" ]] || continue
    python3 -c "import ipaddress,sys; sys.exit(ipaddress.ip_interface(sys.argv[1]) not in ipaddress.ip_network(sys.argv[2]) and ipaddress.ip_interface(sys.argv[1]).ip not in ipaddress.ip_network(sys.argv[2]))" "$ip" "$net" || continue
    idx=$(ls $n/device/infiniband | head -1)
    [[ "$(cat /sys/class/infiniband/$idx/ports/1/gid_attrs/types/$gid 2>/dev/null)" == *v2* ]] || continue
    hcas+=",$idx"
  done
  # A DGX Spark's QSFP port reaches the GB10 over two independent PCIe Gen5 x4 links, so one cabled port shows up as
  # two netdevs and two RoCE devices (rocep1s0f0 and roceP2p1s0f0), and NVIDIA's own two-Spark playbook gives the two
  # twins different subnets - so the scan above never sees the twin and NCCL gets one x4: ~112 Gb/s of the port's 200.
  # Pair the twin by name instead of by subnet: same fN/npM tail, different PCIe prefix. Same conditions as above
  # (link up, a RoCE v2 GID at $gid), and never add a device twice.
  # (only for Spark-style names, <prefix>f<N>np<M>; the check below compares whole comma-separated names, so a twin the
  # subnet scan already added, as when both twins share the link's subnet, is not listed twice)
  local tail=${dev##*f} other2 ib2
  [[ "$dev" =~ f[0-9]+np[0-9]+$ ]] || { echo "$hcas"; return 0; }
  for n in /sys/class/net/*; do
    other2=${n##*/}
    [[ "$other2" == "$dev" || "$other2" != *f"$tail" ]] && continue
    [[ -d $n/device/infiniband && "$(cat $n/operstate 2>/dev/null)" == up ]] || continue
    ib2=$(ls $n/device/infiniband | head -1)
    [[ -n "$ib2" && ",$hcas," != *",$ib2,"* ]] || continue
    [[ "$(cat /sys/class/infiniband/$ib2/ports/1/gid_attrs/types/$gid 2>/dev/null)" == *v2* ]] || continue
    hcas+=",$ib2"
  done
  echo "$hcas"
}

# rails_all <netdev> <gid index>: every rail the link can use: rails() first (the link's own cable: same-subnet
# devices and the PCIe twin), then any other up RoCE netdev that carries one of its own IPv4 addresses as a RoCE v2
# GID at $gid (a second cabled port on another subnet, issue #283). The extra rails are paired and ping-probed by
# probe_rails before use. TF_TP_ROCE_HCA takes the first two of the probed list (the mailbox has kRoceHcas = 2);
# NCCL_IB_HCA takes the whole list.
rails_all() {
  local dev=$1 gid=$2 hcas other n hca ips ip want hit
  hcas=$(rails "$dev" "$gid")
  for n in /sys/class/net/*; do
    other=${n##*/}
    [[ "$other" == "$dev" ]] && continue
    [[ -d $n/device/infiniband && "$(cat $n/operstate 2>/dev/null)" == up ]] || continue
    hca=$(ls $n/device/infiniband | head -1)
    [[ -n "$hca" && ",$hcas," != *",$hca,"* ]] || continue
    [[ "$(cat /sys/class/infiniband/$hca/ports/1/gid_attrs/types/$gid 2>/dev/null)" == *v2* ]] || continue
    ips=$(ip -o -4 addr show dev "$other" | awk '{print $4}' | cut -d/ -f1)
    hit=0
    for ip in $ips; do
      want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"$ip"))
      [[ "$(cat /sys/class/infiniband/$hca/ports/1/gids/$gid 2>/dev/null)" == "$want" ]] && { hit=1; break; }
    done
    if (( hit )); then hcas+=",$hca"; fi
  done
  echo "$hcas"
}

# first_two <comma list>: the first two devices of a rail list (TF_TP_ROCE_HCA accepts at most two).
first_two() {
  local -a xs
  IFS=, read -ra xs <<<"$1"
  echo "${xs[0]}${xs[1]:+,${xs[1]}}"
}

# rail_info <rdma device> [gid index]: "<netdev> <IPv4 address/CIDR> <MTU>" of the port a RoCE device sits on ("- - -"
# when it has none). With a GID index, the IPv4 address whose IPv4-mapped RoCE v2 GID sits at that index is chosen:
# a netdev can hold several IPv4 addresses, and rails_all() may have matched a secondary one.
# Self-contained: it runs on the workers too (its definition is sent over ssh).
rail_info() {
  local n dev cidr ip gid=${2:-} want mtu
  for n in /sys/class/infiniband/"$1"/device/net/*; do
    [[ -d $n ]] || continue
    dev=${n##*/}
    for ip in $(ip -o -4 addr show dev "$dev" | awk '{print $4}'); do
      if [[ -z "$gid" ]]; then cidr=$ip; break; fi
      want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"${ip%/*}"))
      [[ "$(cat "/sys/class/infiniband/$1/ports/1/gids/$gid" 2>/dev/null)" == "$want" ]] && { cidr=$ip; break; }
    done
    mtu=$(cat "$n/mtu" 2>/dev/null || echo 1500)
    echo "$dev ${cidr:--} $mtu"
    return 0
  done
  echo "- - -"
}

# rail_ping <local netdev> <peer address> <MTU>: one rail's traffic reaches the peer's twin - a full-size, unfragmentable
# ping bound to that rail's own port (-I <netdev>: an address alone would be routed out of whichever port of the same
# subnet the kernel picks, usually the cabled one), so an unaddressed, differently-subnetted or smaller-MTU twin fails
# here instead of as vendor_err 0x81 (transport retry exceeded) in the first all-gather (issue #66). Self-contained.
rail_ping() { ping -c2 -W2 -I "$1" -M do -s $(( $3 - 28 )) "$2" >/dev/null 2>&1; }

# The same function on worker i (its definition is sent over ssh).
worker_link_info() { worker "$1" "$(declare -f link_info); link_info $2"; }
# An image's identity by content (its layers' diffIDs and runtime config), the same under Docker's overlay2 and
# containerd image stores: .Id is the config digest under one and the manifest digest under the other, so it never
# matches across a mixed pair (issue #8). The template holds no spaces: worker() passes it through ssh, which
# re-splits arguments. A missing image is "missing". worker_image_ident <i> <image>: on worker i.
IMAGE_IDENT='{{.RootFS.Layers}}{{.Config.Env}}{{.Config.Entrypoint}}{{.Config.Cmd}}{{.Config.WorkingDir}}'
image_ident() { local s; s=$(docker image inspect -f "$IMAGE_IDENT" "$1" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing; }
worker_image_ident() {
  local s; s=$(worker "$1" docker image inspect -f "$IMAGE_IDENT" "$2" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing
}
# cx7_peer <i>: worker i's address on a CX7 port that one of this node's CX7 ports reaches directly (same subnet, no
# gateway), for a worker given by its LAN address (issue #9). Empty when there is none.
cx7_peer() {
  local a route dev
  for a in $(worker "$1" 'for d in /sys/class/net/*; do [ -d "$d/device/infiniband" ] && ip -o -4 addr show dev "${d##*/}"; done' 2>/dev/null |
             awk '{print $4}' | cut -d/ -f1); do
    route=$(ip -o -4 route get "$a" 2>/dev/null) || continue
    [[ "$route" == *" via "* ]] && continue
    dev=$(sed -n 's/.* dev \([^ ]*\).*/\1/p' <<<"$route")
    [[ -d /sys/class/net/$dev/device/infiniband ]] && { echo "$a"; return 0; }
  done
  return 1
}

# probe_rails: before a rail (the PCIe twin of the cabled port, or a second cabled port on another subnet) is used,
# check that it reaches the peer. Rails are paired by shared IPv4 subnet (a second cable has its own subnet, so list
# position says nothing), or by the same RoCE device name on both Sparks; a rail with no partner is dropped. Each
# pair is pinged in both directions; a pair that fails is dropped from both lists with a warning (the first device,
# the link itself, is never probed: the launcher reached the worker over it). HEAD_HCAS / WORKER_HCAS end with the
# same number of devices, in paired order.
probe_rails() {
  local -a h w keep_h=() keep_w=() wdevs=() wcidrs=() wmtus=()
  local k j q hdev hcidr hmtu wdev wcidr wmtu hip wip mtu=0 ok used=" "
  IFS=, read -ra h <<<"$HEAD_HCAS"; IFS=, read -ra w <<<"$WORKER_HCAS"
  if (( ${#h[@]} <= 1 || ${#w[@]} <= 1 )); then
    # one side has only its link device: no extra pair can be formed; trim both to the link device
    HEAD_HCAS=${h[0]:-}; WORKER_HCAS=${w[0]:-}
    return 0
  fi
  [[ -z "${WORKER_DOWN[1]:-}" ]] || { warn "DRY_RUN: the extra rails ($HEAD_HCAS / $WORKER_HCAS) are not probed: the worker cannot be reached"; return 0; }
  keep_h=("${h[0]}"); keep_w=("${w[0]}")
  for (( j = 1; j < ${#w[@]}; j++ )); do
    read -r wdev wcidr wmtu <<<"$(worker 1 "$(declare -f rail_info); rail_info ${w[j]} $WORKER_GID")"
    wdevs[j]=$wdev; wcidrs[j]=$wcidr; wmtus[j]=$wmtu
  done
  for (( k = 1; k < ${#h[@]}; k++ )); do
    read -r hdev hcidr hmtu <<<"$(rail_info "${h[k]}" "$HEAD_GID")"
    j=""
    # 1) the worker rail on the same IPv4 subnet (the peer of this cable)
    for (( q = 1; q < ${#w[@]}; q++ )); do
      [[ "$used" == *" $q "* ]] && continue
      [[ "${wcidrs[q]}" == */* && "$hcidr" == */* ]] || continue
      python3 -c 'import ipaddress,sys; sys.exit(not (ipaddress.ip_interface(sys.argv[1]).network == ipaddress.ip_interface(sys.argv[2]).network))' "$hcidr" "${wcidrs[q]}" 2>/dev/null || continue
      j=$q; break
    done
    # 2) else the same RoCE device name (both Sparks share the netdev naming scheme)
    if [[ -z "$j" ]]; then
      for (( q = 1; q < ${#w[@]}; q++ )); do
        [[ "$used" == *" $q "* ]] && continue
        [[ "${w[q]}" == "${h[k]}" ]] && { j=$q; break; }
      done
    fi
    ok=0
    if [[ -n "$j" ]]; then
      used+="$j "
      wdev=${wdevs[j]}; wcidr=${wcidrs[j]}; wmtu=${wmtus[j]}
      hip=${hcidr%/*}; wip=${wcidr%/*}
      if [[ "$hip" =~ ^[0-9]+(\.[0-9]+){3}$ && "$wip" =~ ^[0-9]+(\.[0-9]+){3}$ && "$hmtu" =~ ^[0-9]+$ && "$wmtu" =~ ^[0-9]+$ ]]; then
        mtu=$(( hmtu < wmtu ? hmtu : wmtu ))
        if rail_ping "$hdev" "$wip" "$mtu" && worker 1 "$(declare -f rail_ping); rail_ping $wdev $hip $mtu"; then ok=1; fi
      fi
    fi
    if (( ok )); then
      keep_h+=("${h[k]}"); keep_w+=("${w[j]}")
      log "Rail ${h[k]} <-> ${w[j]}: $hip <-> $wip reaches the peer (MTU $mtu): used"
    else
      warn "rail ${h[k]} (${hcidr:--}, MTU ${hmtu:--}) <-> ${w[j]:-?} (${wcidr:--}, MTU ${wmtu:--}) does not reach the peer: NOT used, running on fewer rails. Give both twins an IPv4 address on one subnet per rail with the same MTU on both Sparks (README), or set NCCL_RAILS=1 to silence this"
    fi
  done
  HEAD_HCAS=$(IFS=,; echo "${keep_h[*]}"); WORKER_HCAS=$(IFS=,; echo "${keep_w[*]}")
}

# TP=2: HEAD_ADDR / HEAD_DEV / HEAD_HCA / HEAD_GID and WORKER_ADDR / WORKER_DEV / WORKER_HCA / WORKER_GID: the link the
# two ranks talk over (NCCL and the rendezvous). FABRIC_PEER overrides the worker's link address when WORKER is reached
# over another network.
detect_link() {
  local peer=${FABRIC_PEER:-${WORKER#*@}} cx7
  # a host name (an /etc/hosts alias of the CX7 address, say) is resolved first: ``ip route get`` takes addresses only
  if [[ ! "$peer" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then
    peer=$(getent ahostsv4 "$peer" | awk 'NR == 1 {print $1}') || true
    [[ -n "$peer" ]] || die "cannot resolve ${FABRIC_PEER:-${WORKER#*@}} to an IPv4 address"
  fi
  read -r HEAD_ADDR HEAD_DEV HEAD_HCA HEAD_GID <<<"$(link_info "$peer")" || true
  [[ -n "${HEAD_ADDR:-}" ]] || die "no route from this node to $peer"
  # WORKER given by a LAN address (the route goes out a port without RoCE): use the worker's CX7 address instead
  if [[ -z "${FABRIC_PEER:-}" && "${HEAD_HCA:--}" == "-" ]] && cx7=$(cx7_peer 1); then
    log "$peer is reached over $HEAD_DEV, not a CX7 port: using the worker's CX7 address $cx7 for the link (FABRIC_PEER)"
    peer=$cx7
    read -r HEAD_ADDR HEAD_DEV HEAD_HCA HEAD_GID <<<"$(link_info "$peer")" || true
  fi
  read -r WORKER_ADDR WORKER_DEV WORKER_HCA WORKER_GID <<<"$(worker_link_info 1 "$HEAD_ADDR")" || true
  [[ -n "${WORKER_ADDR:-}" ]] || die "the worker has no route back to $HEAD_ADDR"
  # every rail: rails_all() adds any other up RoCE port (a second cabled port on another subnet, #283) to rails()'s
  # own-cable set; probe_rails() pairs and pings them. NCCL gets every probed rail; the TF mailbox (TF_TP_ROCE_HCA,
  # at most two devices) gets the first two.
  HEAD_HCAS=$(rails_all "$HEAD_DEV" "$HEAD_GID")
  WORKER_HCAS=$(worker 1 "$(declare -f rails rails_all); rails_all $WORKER_DEV $WORKER_GID")
  [[ "${NCCL_RAILS:-2}" == 1 ]] && { HEAD_HCAS=$HEAD_HCA; WORKER_HCAS=$WORKER_HCA; }
  [[ "${NCCL_RAILS:-2}" == 1 ]] || probe_rails
  [[ "$(tr ',' '\n' <<<"$HEAD_HCAS" | wc -l)" == "$(tr ',' '\n' <<<"$WORKER_HCAS" | wc -l)" ]] ||
    { HEAD_HCAS=$HEAD_HCA; WORKER_HCAS=$WORKER_HCA; }
  for v in HEAD_HCA HEAD_GID WORKER_HCA WORKER_GID; do
    [[ "${!v}" != "-" ]] || die "no RoCE device or RoCE v2 GID for the link ($v): is $HEAD_DEV / $WORKER_DEV the CX7 port between the Sparks? Set FABRIC_PEER to the worker's CX7 address"
  done
  NODE_DEV=("$HEAD_DEV" "$WORKER_DEV")
  NODE_NCCL_HCAS=("$HEAD_HCAS" "$WORKER_HCAS")
  NODE_HCAS=("$(first_two "$HEAD_HCAS")" "$(first_two "$WORKER_HCAS")")
  NODE_GID=("$HEAD_GID" "$WORKER_GID")
  LINK_HEAD_ADDR[1]=$HEAD_ADDR; LINK_WORKER_ADDR[1]=$WORKER_ADDR
  MASTER_ADDR=${MASTER_ADDR:-$HEAD_ADDR}
}

# The NCCL settings of rank r's container (docker -e arguments): the RoCE link's netdev, RoCE devices (both rails) and GID
# index, as the dsv41 family's two-node README runs them (NCCL_SOCKET_IFNAME, NCCL_IB_HCA, NCCL_IB_GID_INDEX).
# Every other exported NCCL_* variable goes to both ranks unchanged (an A/B of NCCL settings: NCCL_NET_PLUGIN=none,
# NCCL_MAX_NCHANNELS=4, NCCL_IB_QPS_PER_CONNECTION=2, NCCL_DEBUG_SUBSYS=INIT,NET ...); none set: no change. The names and
# values are checked here, in the main shell, before anything is stopped: a value is [A-Za-z0-9_.,:=/-] only (no spaces,
# quotes, $, ;, newlines), because it ends up in a command that the worker's shell runs. NCCL_SOCKET_IFNAME, NCCL_IB_HCA
# and NCCL_IB_GID_INDEX are this script's own (from the link it finds); NCCL_RAILS is its setting, not NCCL's.
NCCL_EXTRA_ENV=()
NCCL_ARGS=()
nccl_extra_collect() {
  local name val
  NCCL_EXTRA_ENV=()
  while IFS= read -r name; do
    [[ "$name" =~ ^NCCL_[A-Za-z0-9_]+$ ]] || continue
    val=${!name}
    case "$name" in
      NCCL_RAILS) continue ;;
      NCCL_SOCKET_IFNAME|NCCL_IB_HCA|NCCL_IB_GID_INDEX) warn "$name is set by this script (from the link it finds): your value is ignored"; continue ;;
    esac
    if [[ -z "$val" ]]; then warn "$name is empty: not passed on"; continue; fi
    [[ "$val" =~ ^[A-Za-z0-9_.,:=/-]+$ ]] || die "$name has a value with characters outside A-Z a-z 0-9 _ . , : = / - (it goes into a shell command on the worker): not passed on, nothing started"
    [[ "$name" == NCCL_DEBUG ]] || NCCL_EXTRA_ENV+=("$name=$val")
  done < <(compgen -e | LC_ALL=C sort | grep -E '^NCCL_' || true)
}

nccl_env() {
  local dev=$1 hcas=$2 gid=$3
  NCCL_ARGS=(-e "NCCL_SOCKET_IFNAME=$dev" -e "NCCL_IB_HCA=$hcas" -e "NCCL_IB_GID_INDEX=$gid")
  [[ -z "${NCCL_DEBUG:-}" ]] || NCCL_ARGS+=(-e "NCCL_DEBUG=$NCCL_DEBUG")
  local x; for x in "${NCCL_EXTRA_ENV[@]}"; do NCCL_ARGS+=(-e "$x"); done
  # the same arguments as one line for a remote shell: any word with a character outside [A-Za-z0-9_.,:=/@%+-] is
  # shell-quoted (printf %q), so a value can never be taken for shell syntax there (the values nccl_extra_collect lets
  # through need no quoting, which keeps the line as it always was)
  local out="" w
  for w in "${NCCL_ARGS[@]}"; do
    if [[ "$w" =~ ^[A-Za-z0-9_.,:=/@%+-]+$ ]]; then out+="$w "; else out+="$(printf '%q' "$w") "; fi
  done
  echo "${out% }"
}
rank_nccl_env() { nccl_env "${NODE_DEV[$1]}" "${NODE_NCCL_HCAS[$1]:-${NODE_HCAS[$1]}}" "${NODE_GID[$1]}"; }
# rank_nccl_args <r>: the same as the array NCCL_ARGS (docker arguments), for a command run here without a shell between
rank_nccl_args() { nccl_env "${NODE_DEV[$1]}" "${NODE_NCCL_HCAS[$1]:-${NODE_HCAS[$1]}}" "${NODE_GID[$1]}" >/dev/null; }

# detect_links: the one link of two Sparks (start.sh and prepare.sh call it; the GLM scripts' name for it at any TP).
detect_links() { detect_link; }

# Rank 0's checkpoint volume (HEAD_NFS_SERVER): like ensure_nfs_volume, for this Spark. Prints what rank 0 mounts at /hf.
head_hf_mount() {
  [[ -n "$HEAD_NFS_SERVER" ]] || { echo "$HF_CACHE"; return 0; }
  local have
  have=$(docker volume inspect -f '{{index .Options "device"}} {{index .Options "o"}}' "$HEAD_NFS_VOLUME" 2>/dev/null || true)
  if [[ -z "$have" ]]; then
    docker volume create --driver local --opt type=nfs --opt device=":$NFS_PATH" \
      --opt o="addr=$HEAD_NFS_SERVER,nfsvers=4.2,ro,nconnect=8,rsize=1048576,wsize=1048576,hard,timeo=600" "$HEAD_NFS_VOLUME" >/dev/null ||
      die "could not create the docker volume $HEAD_NFS_VOLUME here"
  elif [[ "${have%% *}" != ":$NFS_PATH" || "$have" != *"addr=$HEAD_NFS_SERVER,"* ]]; then
    die "the docker volume $HEAD_NFS_VOLUME here is ${have%% *} from ${have#* }, not :$NFS_PATH from $HEAD_NFS_SERVER: remove it (docker volume rm $HEAD_NFS_VOLUME) or set HEAD_NFS_VOLUME / HEAD_NFS_SERVER"
  fi
  echo "$HEAD_NFS_VOLUME"
}

# mem_available_gib: MemAvailable here, in GiB (one decimal)
# mem_available_gib: what start.sh's MIN_AVAIL_GIB check counts here, MemAvailable plus the pages parked on the per-CPU
# free lists (mem_counting below; plain MemAvailable if /proc/zoneinfo cannot be read)
mem_available_gib() { local m; m=$(mem_counting 2>/dev/null) && echo "${m%% *}" || awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo; }
# mem_counting: MemAvailable plus the pages parked on the per-CPU free lists, as the engine's startup budget counts it
# (scripts/memavail.sh; start.sh's MIN_AVAIL_GIB check)
source "${_cfg_root:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/memavail.sh"

# await_memory: sets HERE_GB and WORKER_GB (GiB) to the memory available on this Spark and on worker 1, once both reach
# MIN_AVAIL_GIB or after MIN_AVAIL_WAIT_S seconds at the latest (returns 1 then; the caller words the refusal). A build or a large
# copy that has just ended leaves page cache that MemAvailable counts only as it is written back (111.6 GiB was read a few
# seconds after a build, 119 GiB once it settled), so one reading right after it refuses a start the Spark can take.
await_memory() {
  local waited=0
  while :; do
    HERE_GB=$(mem_available_gib)
    WORKER_GB=$(worker 1 "$(declare -f mem_counting mem_available_gib); mem_available_gib" 2>/dev/null || echo 0)
    awk -v a="$HERE_GB" -v b="$WORKER_GB" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a >= m && b >= m)}' && return 0
    (( waited < MIN_AVAIL_WAIT_S )) || return 1
    sleep 2
    waited=$((waited + 2))
  done
}

# The memory guard (scripts/memguard.sh) on this Spark and on the worker, which gets a copy of the script.
MEMGUARD_REMOTE_DIR='$HOME/.cache/dsv41-tensorfold'
memguard_start() {
  awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}' || return 0
  "$_cfg_root/scripts/memguard.sh" start "$CONTAINER_NAME" "$MEMGUARD_GIB" "$LOG_DIR/memguard.log" "$STATE_DIR/memguard.pid" "$MEMGUARD_HOLD_S" "$MEMGUARD_HARD_GIB" ||
    die "the memory guard did not start here"
  local i
  for i in $(worker_ids); do
    worker "$i" "mkdir -p $MEMGUARD_REMOTE_DIR/logs && cat > $MEMGUARD_REMOTE_DIR/memguard.sh && chmod +x $MEMGUARD_REMOTE_DIR/memguard.sh" \
      < "$_cfg_root/scripts/memguard.sh" || die "could not copy the memory guard to $(worker_host "$i")"
    worker "$i" "$MEMGUARD_REMOTE_DIR/memguard.sh start '$CONTAINER_NAME' $MEMGUARD_GIB $MEMGUARD_REMOTE_DIR/logs/memguard.log $MEMGUARD_REMOTE_DIR/memguard.pid $MEMGUARD_HOLD_S $MEMGUARD_HARD_GIB" ||
      die "the memory guard did not start on $(worker_host "$i")"
  done
  log "Memory guard on: each rank's container is killed when the memory available stays under $MEMGUARD_GIB GiB for $MEMGUARD_HOLD_S s, or falls under $MEMGUARD_HARD_GIB GiB (log: memguard.log)"
}
memguard_stop() {
  local i
  "$_cfg_root/scripts/memguard.sh" stop "$STATE_DIR/memguard.pid" 2>/dev/null || true
  for i in $(configured_workers); do
    worker "$i" "[ -x $MEMGUARD_REMOTE_DIR/memguard.sh ] && $MEMGUARD_REMOTE_DIR/memguard.sh stop $MEMGUARD_REMOTE_DIR/memguard.pid; true" 2>/dev/null || true
  done
}

# Bounded local docker helper so a hung daemon cannot stall lifecycle probes indefinitely.
# Pass DOCKER_TIMEOUT_S to override the default 15s client timeout (e.g. for docker stop -t 30).
_docker_bounded() {
  local limit=${DOCKER_TIMEOUT_S:-15}
  if command -v timeout >/dev/null 2>&1; then
    timeout "$limit" docker "$@"
  else
    docker "$@"
  fi
}

# Resilient local container wait: distinguishes transient docker-wait/daemon errors from confirmed exit.
# Prints the container's numeric exit code on stdout (1 if confirmed missing) and returns 0.
container_wait_code() {
  local target=$1 poll_s=${2:-2} out state running code list_out rc tmpout="" cpid="" is_hex=0 cid cname found
  [[ "$target" =~ ^[0-9a-f]{12,64}$ ]] && is_hex=1
  tmpout=$(mktemp "${TMPDIR:-/tmp}/dsv41-wait.XXXXXX") || tmpout=""
  trap '[[ -n "$cpid" ]] && { kill "$cpid" 2>/dev/null || true; wait "$cpid" 2>/dev/null || true; }; [[ -n "$tmpout" ]] && rm -f -- "$tmpout"; exit 130' INT TERM
  while :; do
    out=""
    if [[ -n "$tmpout" ]]; then
      : > "$tmpout"
      docker wait "$target" > "$tmpout" 2>/dev/null & cpid=$!
      rc=0; wait "$cpid" 2>/dev/null || rc=$?; cpid=""
      (( rc == 0 )) && out=$(cat "$tmpout" 2>/dev/null || true)
      if (( rc == 0 )) && [[ "$out" =~ ^[0-9]+$ ]]; then
        rm -f -- "$tmpout"
        trap - INT TERM
        echo "$out"
        return 0
      fi
    fi
    if state=$(_docker_bounded inspect -f '{{.State.Running}} {{.State.ExitCode}}' "$target" 2>/dev/null); then
      read -r running code <<< "$state"
      if [[ "$running" == false && "$code" =~ ^[0-9]+$ ]]; then
        [[ -n "$tmpout" ]] && rm -f -- "$tmpout"
        trap - INT TERM
        echo "$code"
        return 0
      fi
      if [[ "$running" == true ]]; then
        [[ -n "$tmpout" ]] && warn "docker wait for $target returned unexpectedly while container is still running; retrying"
        sleep "$poll_s" & cpid=$!; wait "$cpid" 2>/dev/null || true; cpid=""
        continue
      fi
    fi
    rc=0
    list_out=$(_docker_bounded ps -a --no-trunc --format '{{.ID}} {{.Names}}' 2>/dev/null) || rc=$?
    if (( rc == 0 )); then
      found=0
      while IFS=' ' read -r cid cname _; do
        [[ -n "$cid" ]] || continue
        if [[ "$cid" == "$target" || "$cname" == "$target" ]] || { (( is_hex )) && [[ "$cid" == "$target"* ]]; }; then
          found=1
          break
        fi
      done <<< "$list_out"
      if (( ! found )); then
        [[ -n "$tmpout" ]] && rm -f -- "$tmpout"
        trap - INT TERM
        echo 1
        return 0
      fi
    fi
    warn "transient error waiting on container $target; retrying"
    sleep "$poll_s" & cpid=$!; wait "$cpid" 2>/dev/null || true; cpid=""
  done
}

# Single-SSH tri-state probe for worker rank container: prints running | stopped | missing | unknown.
# Spawns ssh directly as a tracked child so SIGTERM terminates the underlying SSH process immediately.
worker_container_state() {
  local i=$1 c=$2 q remote_cmd out="" tmp="" spid="" rc=0
  [[ -z "${WORKER_DOWN[$i]:-}" ]] || { echo unknown; return 0; }
  printf -v q '%q' "$c"
  tmp=$(mktemp "${TMPDIR:-/tmp}/dsv41-wstate.XXXXXX") || { echo unknown; return 0; }
  trap '[[ -n "$spid" ]] && { kill "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; }; rm -f -- "$tmp"; exit 130' INT TERM
  remote_cmd="
    _d() { if command -v timeout >/dev/null 2>&1; then timeout 15 docker \"\$@\"; else docker \"\$@\"; fi; }
    if s=\$(_d inspect -f '{{.State.Running}}' $q 2>/dev/null); then
      case \"\$s\" in
        true)  echo running; exit 0 ;;
        false) echo stopped; exit 0 ;;
        *)     echo unknown; exit 0 ;;
      esac
    fi
    if names=\$(_d ps -a --format '{{.Names}}' 2>/dev/null); then
      found=0
      while IFS= read -r name; do
        if [[ \"\$name\" == $q ]]; then
          found=1
          break
        fi
      done <<< \"\$names\"
      if (( found )); then
        echo unknown
      else
        echo missing
      fi
    else
      echo unknown
    fi
  "
  ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "$(worker_host "$i")" \
    "bash -c $(printf '%q' "$remote_cmd")" > "$tmp" 2>/dev/null & spid=$!
  wait "$spid" 2>/dev/null || rc=$?
  spid=""
  (( rc == 0 )) && out=$(cat "$tmp" 2>/dev/null || true)
  rm -f -- "$tmp"
  trap - INT TERM
  case "$out" in
    running|stopped|missing|unknown) echo "$out" ;;
    *) echo unknown ;;
  esac
}

# Protocol-level health check from rank 0 to the vision sidecar (4-byte LE JSON frame + 8-byte LE payload len).
vision_ready() {
  python3 - "$1" <<'PY' >/dev/null 2>&1
import json, socket, struct, sys

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("short read")
        buf.extend(chunk)
    return bytes(buf)

host, port = sys.argv[1].rsplit(":", 1)
with socket.create_connection((host, int(port)), timeout=2) as s:
    s.settimeout(2)
    req = b'{"ping":true}'
    s.sendall(struct.pack("<I", len(req)) + req)
    (hdr_len,) = struct.unpack("<I", recv_exact(s, 4))
    if hdr_len > 65536:
        raise ValueError("oversized pong header")
    hdr = json.loads(recv_exact(s, hdr_len))
    (payload_len,) = struct.unpack("<Q", recv_exact(s, 8))
    if hdr.get("ok") is not True or payload_len != 0:
        raise ValueError("unexpected pong")
PY
}

# ---------------------------------------------------------------- session cache disk guard
# SESSION_DISK_GIB caps one identity folder, and every new image or cache-relevant setting starts another without
# deleting the last one. While both ranks are stopped, start.sh keeps the SESSION_DISK_KEEP newest folders on each
# Spark, then deletes older ones until a full new folder fits with 8 GiB of headroom. The newest folder always stays,
# and it warns without blocking start if space is still short.

# session_cache_trim <dir> <keep|all> <want KiB free>: runs as root inside the image (the folders are root's, mode 700),
# so its definition is sent there. It touches only real folders with a 16-digit hexadecimal name that hold nothing but
# rank folders. Prints one line per folder and the free space left.
session_cache_trim() {
  local dir=$1 keep=$2 want=$3 line d kib i stamp free
  local -a names=()
  [[ -d "$dir" && -n "$want" ]] || { echo "no session folder at $dir"; return 1; }
  free_kib() { df -Pk -- "$dir" | awk 'NR == 2 && $4 ~ /^[0-9]+$/ {print $4}'; }
  gib() { awk -v k="$1" 'BEGIN {printf "%.1f", k / 1048576}'; }
  drop() {
    kib=$(du -sk -- "$dir/$1" | cut -f1)
    if rm -rf --one-file-system -- "${dir:?}/$1"; then echo "removed $1 ($(gib "$kib") GiB)"; else echo "could not remove $1"; return 1; fi
  }
  while IFS= read -r line; do names+=("${line#* }"); done < <(
    for d in "$dir"/*; do
      [[ -d "$d" && ! -L "$d" && "${d##*/}" =~ ^[0-9a-f]{16}$ ]] || continue
      [[ -z "$(find "$d" -mindepth 1 -maxdepth 1 ! \( -type d -name 'rank[0-9]*' \) -print -quit)" ]] || continue
      stamp=$(find "$d" -maxdepth 2 -printf '%T@\n' | LC_ALL=C sort -rn | head -n 1)
      echo "$stamp ${d##*/}"
    done | LC_ALL=C sort -rn)
  if [[ "$keep" != all ]]; then
    for (( i = ${#names[@]} - 1; i >= keep && i >= 1; i-- )); do
      drop "${names[i]}" || return 1
      unset "names[i]"
    done
    while (( ${#names[@]} > 1 )); do
      free=$(free_kib)
      [[ -n "$free" ]] || { echo "cannot read the free space, so no more folders are deleted"; break; }
      (( free < want )) || break
      i=$(( ${#names[@]} - 1 ))
      drop "${names[i]}" || return 1
      unset "names[i]"
    done
  fi
  for d in "${names[@]}"; do echo "kept $d ($(gib "$(du -sk -- "$dir/$d" | cut -f1)") GiB)"; done
  free=$(free_kib)
  [[ -z "$free" ]] || echo "free $free"   # unreadable: the caller keeps its own earlier reading
}

# session_cache_state <dir>: "<folders> <KiB free>", readable without root. Runs on the worker too.
session_cache_state() {
  local d n=0
  for d in "$1"/*; do [[ ! -d "$d" || -L "$d" || ! "${d##*/}" =~ ^[0-9a-f]{16}$ ]] || n=$((n + 1)); done
  echo "$n $(df -Pk -- "$1" | awk 'NR == 2 {print $4}')"
}

check_session_disk_knobs() {
  check_nonneg_finite_gib SESSION_DISK_GIB "$SESSION_DISK_GIB"
  [[ "$SESSION_DISK_KEEP" == all || "$SESSION_DISK_KEEP" =~ ^[1-9][0-9]{0,2}$ ]] || \
    die "SESSION_DISK_KEEP must be a whole number from 1 to 999, or all, not $SESSION_DISK_KEEP"
}

# session_cache_check: both Sparks, one after the other. The caller has stopped both ranks.
session_cache_check() {
  local r where dir state n free want out line cmd headroom_gib=8
  [[ "$SESSIONS" == 1 && "$SESSION_DISK" == 1 ]] || return 0
  want=$(LC_ALL=C awk -v c="$SESSION_DISK_GIB" -v f="$headroom_gib" 'BEGIN {printf "%d", (c + f) * 1048576}')
  for r in 0 1; do
    if (( r == 0 )); then where="this Spark"; dir=$SESSIONS_DIR; else where=$(worker_host 1); dir=$WORKER_SESSIONS_DIR; fi
    if (( r == 0 )); then state=$(session_cache_state "$dir") || state=""
    else state=$(worker 1 "$(declare -f session_cache_state); mkdir -p $dir && session_cache_state $dir") || state=""; fi
    if [[ ! "$state" =~ ^[0-9]+\ [0-9]+$ ]]; then warn "cannot read the session cache's disk on $where"; continue; fi
    n=${state% *}; free=${state#* }
    if [[ "$SESSION_DISK_KEEP" != all ]] && (( n > SESSION_DISK_KEEP || (n > 1 && free < want) )); then
      cmd="$(declare -f session_cache_trim); session_cache_trim /sessions $SESSION_DISK_KEEP $want"
      if (( r == 0 )); then
        out=$(docker run --rm --network none --entrypoint bash -v "$dir:/sessions" "$IMAGE" -c "$cmd") || out+=$'\n'"failed"
      else
        out=$(worker 1 "docker run --rm --network none --entrypoint bash -v $dir:/sessions $(printf '%q' "$IMAGE") -c $(printf '%q' "$cmd")") || out+=$'\n'"failed"
      fi
      while IFS= read -r line; do
        case "$line" in
          "removed "*|"kept "*) log "Session cache on $where: $line" ;;
          "free "*) free=${line#free } ;;
          "") ;;
          *) warn "session cache on $where: $line" ;;
        esac
      done <<<"$out"
    fi
    if (( free < want )); then
      warn "only $(( free / 1048576 )) GiB free on $where for the session cache ($SESSION_DISK_GIB GiB cap + ${headroom_gib} GiB headroom): free some disk or lower SESSION_DISK_GIB"
    else
      log "Session cache on $where: $(( free / 1048576 )) GiB free (cap $SESSION_DISK_GIB GiB a folder, keeping $SESSION_DISK_KEEP)"
    fi
  done
}

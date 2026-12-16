#!/usr/bin/env bash
# Boot-time launcher for TP3 (used by systemd/dsv41-tp3.service): waits until both workers answer over
# the fabric with docker up and >=100 GiB MemAvailable on every node, then runs start-tp3.sh.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
unset BASH_ENV
W=(admin@192.168.100.11 spark-2b26@192.168.100.12)
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
for t in $(seq 1 60); do
  ok=1
  [ "$(avail)" -ge 100 ] || ok=0
  for h in "${W[@]}"; do
    m=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" "docker info >/dev/null 2>&1 && awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo" 2>/dev/null)
    [ -n "$m" ] && [ "$m" -ge 100 ] || ok=0
  done
  [ $ok = 1 ] && exec ./start-tp3.sh
  echo "tp3-autostart: waiting for workers/memory (try $t/60)"; sleep 20
done
echo "tp3-autostart: workers or memory not ready after 20 min, giving up"; exit 1

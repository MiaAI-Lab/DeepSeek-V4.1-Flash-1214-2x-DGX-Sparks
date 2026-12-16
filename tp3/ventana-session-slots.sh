#!/usr/bin/env bash
# Window test (interrupts :8888 ~6-12 min): sessions over several slots. Keeps PARALLEL=2 SESSION_SLOTS=1
# only if both test suites pass; otherwise relaunches the safe default (PARALLEL=1).
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
unset BASH_ENV
L=~/tp3-dsv41/logs/ventana-$(date +%Y%m%d-%H%M); mkdir -p "$L"
PARALLEL=2 SESSION_SLOTS=1 ./start-tp3.sh > "$L/start.log" 2>&1 || echo "launch failed"
docker logs dsv41-tp3 2>&1 | grep -iE 'sessions' > "$L/sessions-lines.log"
if python3 -I tp3/tests/test_tp3.py > "$L/test_tp3.log" 2>&1 && python3 -I tp3/tests/test_session_slots.py http://192.168.10.15:8888/v1 3 > "$L/test_slots.log" 2>&1; then
  echo "PASS: keeping PARALLEL=2 SESSION_SLOTS=1 (logs $L)"
else
  echo "FAIL: reverting to PARALLEL=1 (logs $L)"; tail -5 "$L"/test_*.log
  ./start-tp3.sh stop >/dev/null; PARALLEL=1 ./start-tp3.sh > "$L/revert.log" 2>&1 && echo "reverted, API up"
fi

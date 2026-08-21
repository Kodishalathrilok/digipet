#!/bin/bash
# Fast-drop reliability harness for item 3.
# $1 = label, $2 = steps, $3 = delay ms, $4 = count
LABEL="$1"; STEPS="$2"; DELAY="$3"; N="${4:-20}"
TO="${TO:-958,1010}"; FROM="${FROM:-958,500}"
ok=0; fail=0
for i in $(seq 1 "$N"); do
  if timeout 30 ./target/debug/drag-sim.exe --to=$TO --from=$FROM \
       --steps=$STEPS --delay=$DELAY --timeout=5000 >/dev/null 2>&1; then
    ok=$((ok+1)); printf "."
  else
    fail=$((fail+1)); printf "X"
  fi
  sleep 0.25
done
echo ""
echo "$LABEL: accepted $ok/$N  (steps=$STEPS delay=${DELAY}ms)"

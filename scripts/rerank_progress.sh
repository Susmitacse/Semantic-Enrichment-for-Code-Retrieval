#!/bin/bash
# Progress of the reranking scheduler: the current run (queries done / total,
# percent, elapsed, ETA, speed, LLM calls in flight) and the job queue.
#
# Usage:
#   scripts/rerank_progress.sh            # print once
#   watch -n 30 scripts/rerank_progress.sh   # refresh every 30 s (Ctrl+C to stop)
cd "$(dirname "$0")/.."

bar() {  # bar <percent>
  local pct=$1 width=40 filled
  filled=$(( pct * width / 100 ))
  printf '[%s%s] %3d%%' "$(printf '%*s' "$filled" '' | tr ' ' '#')" "$(printf '%*s' $((width - filled)) '' | tr ' ' '.')" "$pct"
}

echo "=== Reranking progress  ($(date -u '+%F %T') UTC) ==="
PID=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /rerank\.py/ {print $1}' | head -1)
if [ -z "$PID" ]; then
  echo "No reranking run in progress."
else
  CMD=$(tr '\0' ' ' < /proc/"$PID"/cmdline)
  MODEL=$(grep -oE -- '--llm_model [^ ]+' <<< "$CMD" | cut -d' ' -f2)
  DS=$(grep -oE -- '--dataset [^ ]+' <<< "$CMD" | cut -d' ' -f2)
  MODE=$(grep -oE -- '--mode [^ ]+' <<< "$CMD" | cut -d' ' -f2)
  FIRST=$(grep -oE -- '--first_stage_results [^ ]+' <<< "$CMD" | cut -d' ' -f2 | xargs basename)
  BATCH=$(grep -oE -- '--batch_size [0-9]+' <<< "$CMD" | cut -d' ' -f2)
  LOG=$(ls -t logs/reranking_scheduler/*/*.log 2>/dev/null | head -1)
  LAST=$(tail -c 400 "$LOG" | grep -oE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:?]+, *[0-9.?]+(s/it|it/s)\]' | tail -1)
  echo "Model:        $MODEL"
  echo "Dataset:      $DS    reranker input: $MODE"
  echo "First stage:  $FIRST"
  if [ -n "$LAST" ]; then
    DONE=${LAST%%/*}; REST=${LAST#*/}; TOTAL=${REST%% *}
    ELAPSED=$(sed -E 's/.*\[([0-9:]+)<.*/\1/' <<< "$LAST")
    ETA=$(sed -E 's/.*<([0-9:?]+),.*/\1/' <<< "$LAST")
    SPEED=$(sed -E 's/.*, *([0-9.?]+(s\/it|it\/s))\]/\1/' <<< "$LAST")
    PCT=$(( DONE * 100 / TOTAL ))
    echo "Queries:      $(bar "$PCT")  $DONE / $TOTAL"
    echo "Elapsed:      $ELAPSED    remaining: ~$ETA    speed: $SPEED"
  else
    echo "Queries:      starting (loading data / building prompts)"
  fi
  INFLIGHT=$(ls -l /proc/"$PID"/fd 2>/dev/null | grep -c socket)
  echo "LLM calls:    ~$INFLIGHT in flight (limit $BATCH)"
fi

echo
echo "=== Queue ==="
bash -c 'source <(sed -n "/^declare -A METADATA_PATHS/,/^if \[ -n \"\${WAIT_PID/p" scripts/run_reranking_scheduler.sh | sed "\$d")
  n=0; done_n=0
  for J in "${JOBS[@]}"; do
    IFS="|" read -r L D R M F <<< "$J"; F=${F:-metadata_code}; n=$((n+1))
    o=$(out_dir "$L" "$D" "$R" "$M" "$F")
    if ls "$o"/*_metrics.json >/dev/null 2>&1; then s="done"; done_n=$((done_n+1)); else s="-"; fi
    printf "  %-5s %-27s %-19s %-14s %-19s fs=%s\n" "$s" "$L" "$D" "$R" "$M" "$F"
  done
  echo "  $done_n / $n runs done"'

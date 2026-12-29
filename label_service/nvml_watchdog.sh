#!/usr/bin/env bash
set -euo pipefail

LOG="/home/toky/imu_train/label_service/nvml_watchdog.log"

if ! nvidia-smi >/dev/null 2>&1; then
  exit 0
fi

for c in label_service-label-service-1 label_service-edge-service-1; do
  if ! docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null | grep -qx true; then
    continue
  fi
  if docker exec "$c" nvidia-smi >/dev/null 2>&1; then
    continue
  fi
  if [ "$c" = "label_service-label-service-1" ] && pgrep -f "train_v2.py" >/dev/null 2>&1; then
    echo "$(date '+%F %T') [WARN] $c NVML broken, but train_v2.py is running; skipping restart" >> "$LOG"
    continue
  fi
  echo "$(date '+%F %T') [HEAL] $c NVML broken -> restarting container" >> "$LOG"
  docker restart "$c" >> "$LOG" 2>&1 || true
done

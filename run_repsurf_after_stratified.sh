#!/bin/bash
# 等 Stratified sweep 跑完后自动启动 RepSurf sweep

STRATIFIED_PID=$(pgrep -f "sweep_bone.sh" | head -1)

if [ -n "$STRATIFIED_PID" ]; then
    echo "Waiting for Stratified sweep (PID: $STRATIFIED_PID) to finish..."
    while kill -0 "$STRATIFIED_PID" 2>/dev/null; do
        sleep 60
    done
    echo "Stratified sweep finished at $(date)"
fi

echo "Starting RepSurf sweep at $(date)"
cd /home/siton01/md0/crf/gspj/RepSurf/segmentation
bash scripts/bone/sweep_repsurf.sh
echo "RepSurf sweep finished at $(date)"

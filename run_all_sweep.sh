#!/bin/bash
# 总调度: 等 dpr0.5 跑完 → 补跑 Stratified 剩余 7 组 → 跑 RepSurf 9 组
set -f  # disable globbing

# ========== 1. 等 dpr0.5 跑完 ==========
DPR_PID=$(pgrep -f "sweep_dpr0.5" | head -1)
if [ -n "$DPR_PID" ]; then
    echo "[$(date)] Waiting for Stratified dpr0.5 (PID: $DPR_PID) ..."
    while kill -0 "$DPR_PID" 2>/dev/null; do
        sleep 30
    done
    echo "[$(date)] dpr0.5 finished."
fi

# ========== 2. 补跑 Stratified 失败的 7 组 ==========
echo ""
echo "========================================="
echo " Stratified Transformer: re-run 7 failed experiments"
echo "========================================="

cd /home/siton01/md0/crf/gspj/Stratified-Transformer
CONFIG=config/bone/bone_stratified_transformer.yaml
GPU_OPTS="train_gpu [0,1,2,3] sync_bn True"

declare -A RUNS
RUNS[lr0.006]="base_lr 0.006 ${GPU_OPTS} save_path runs/sweep_lr0.006"
RUNS[lr0.024]="base_lr 0.024 ${GPU_OPTS} save_path runs/sweep_lr0.024"
RUNS[wd0.001]="weight_decay 0.001 ${GPU_OPTS} save_path runs/sweep_wd0.001"
RUNS[wd0.05]="weight_decay 0.05 ${GPU_OPTS} save_path runs/sweep_wd0.05"
RUNS[dpr0.1]="drop_path_rate 0.1 ${GPU_OPTS} save_path runs/sweep_dpr0.1"
RUNS[combo1]="base_lr 0.006 weight_decay 0.05 drop_path_rate 0.3 ${GPU_OPTS} save_path runs/sweep_combo1"
RUNS[combo2]="base_lr 0.024 weight_decay 0.001 drop_path_rate 0.1 ${GPU_OPTS} save_path runs/sweep_combo2"

for name in "${!RUNS[@]}"; do
    echo ""
    echo ">>> [$name] Starting: ${RUNS[$name]}"
    echo ">>> $(date)"
    python3 train.py --config ${CONFIG} ${RUNS[$name]} 2>&1 | tee runs/sweep_${name}.log
    echo ">>> [$name] Finished: $(date)"
    echo "-----------------------------------------"
done

echo ""
echo "[$(date)] All Stratified Transformer sweep runs completed."

# ========== 3. 跑 RepSurf 全部 9 组 ==========
echo ""
echo "========================================="
echo " RepSurf Hyperparameter Sweep"
echo "========================================="

cd /home/siton01/md0/crf/gspj/RepSurf/segmentation
bash scripts/bone/sweep_repsurf.sh

echo ""
echo "[$(date)] All sweeps completed."

#!/bin/bash
# Stratified Transformer 超参搜索 (4 GPU)
# 基准: base_lr=0.012, weight_decay=0.01, drop_path_rate=0.3, drop_rate=0.5, epochs=50
set -f  # disable globbing so [0,1,2,3] is not expanded

cd "$(dirname "$0")/.."

CONFIG=config/bone/bone_stratified_transformer.yaml

GPU_OPTS="train_gpu [0,1,2,3] sync_bn True"

declare -A RUNS

# --- 学习率 ---
RUNS[lr0.006]="base_lr 0.006 ${GPU_OPTS} save_path runs/sweep_lr0.006"
RUNS[lr0.024]="base_lr 0.024 ${GPU_OPTS} save_path runs/sweep_lr0.024"

# --- weight_decay ---
RUNS[wd0.001]="weight_decay 0.001 ${GPU_OPTS} save_path runs/sweep_wd0.001"
RUNS[wd0.05]="weight_decay 0.05 ${GPU_OPTS} save_path runs/sweep_wd0.05"

# --- drop_path_rate ---
RUNS[dpr0.1]="drop_path_rate 0.1 ${GPU_OPTS} save_path runs/sweep_dpr0.1"
RUNS[dpr0.5]="drop_path_rate 0.5 ${GPU_OPTS} save_path runs/sweep_dpr0.5"

# --- 组合: 较优候选 ---
RUNS[combo1]="base_lr 0.006 weight_decay 0.05 drop_path_rate 0.3 ${GPU_OPTS} save_path runs/sweep_combo1"
RUNS[combo2]="base_lr 0.024 weight_decay 0.001 drop_path_rate 0.1 ${GPU_OPTS} save_path runs/sweep_combo2"

echo "========================================="
echo " Stratified Transformer Hyperparameter Sweep"
echo " Total runs: ${#RUNS[@]}"
echo "========================================="

for name in "${!RUNS[@]}"; do
    echo ""
    echo ">>> [$name] Starting: ${RUNS[$name]}"
    echo ">>> $(date)"
    python3 train.py --config ${CONFIG} ${RUNS[$name]} 2>&1 | tee runs/sweep_${name}.log
    echo ">>> [$name] Finished: $(date)"
    echo "-----------------------------------------"
done

echo ""
echo "All Stratified Transformer sweep runs completed."

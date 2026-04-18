#!/bin/bash
# Stratified Transformer 尺度参数搜索
# 基准用之前最优: lr=0.006, wd=0.05, dpr=0.3
# 当前尺度: voxel_size=0.04, grid_size=0.04, quant_size=0.01, window_size=4, k=16
set -f

cd "$(dirname "$0")/.."
CONFIG=config/bone/bone_stratified_transformer.yaml
BASE="base_lr 0.006 weight_decay 0.05 train_gpu [0,1,2,3] sync_bn True"

declare -A RUNS

# --- voxel/grid 尺度 (quant_size 同步缩放) ---
RUNS[voxel0.02]="${BASE} voxel_size 0.02 grid_size 0.02 quant_size 0.005 save_path runs/scale_voxel0.02"
RUNS[voxel0.06]="${BASE} voxel_size 0.06 grid_size 0.06 quant_size 0.02  save_path runs/scale_voxel0.06"

# --- window_size (注意力窗口) ---
RUNS[win2]="${BASE} window_size 2 save_path runs/scale_win2"
RUNS[win8]="${BASE} window_size 8 save_path runs/scale_win8"

# --- k (KNN 邻居数) ---
RUNS[k8]="${BASE} k 8  save_path runs/scale_k8"
RUNS[k32]="${BASE} k 32 save_path runs/scale_k32"

echo "========================================="
echo " Stratified Transformer Scale Sweep"
echo " Total runs: ${#RUNS[@]}"
echo "========================================="

for name in "${!RUNS[@]}"; do
    echo ""
    echo ">>> [$name] Starting: ${RUNS[$name]}"
    echo ">>> $(date)"
    python3 train.py --config ${CONFIG} ${RUNS[$name]} 2>&1 | tee runs/scale_${name}.log
    echo ">>> [$name] Finished: $(date)"
    echo "-----------------------------------------"
done

echo ""
echo "All Stratified scale sweep runs completed."

#!/bin/bash
# RepSurf 尺度参数搜索
# 基准用之前最优: lr=0.012
# 当前尺度: voxel_size=0.04, voxel_max=80000, group_size=8

cd "$(dirname "$0")/../.."
export PYTHONPATH=./
export TORCH_CUDA_ARCH_LIST="8.6"

BASE_ARGS="--dataset Bone --batch_size 32 --batch_size_val 32 --workers 8 --gpus 0 1 2 3 \
--model repsurf.repsurf_umb_ssg --optimizer AdamW --min_val 1 --epoch 50 \
--test_area 5 --learning_rate 0.012 --lr_decay 0.1 --lr_decay_epochs 30 40 \
--weight_decay 1e-2 --freeze_epoch 5 --aug_scale --aug_rotate rot_z --aug_flip"

declare -a NAMES
declare -a EXTRA_ARGS

# --- voxel_size ---
NAMES+=("voxel0.02")
EXTRA_ARGS+=("--override_voxel_size 0.02 --override_voxel_max 120000")

NAMES+=("voxel0.06")
EXTRA_ARGS+=("--override_voxel_size 0.06 --override_voxel_max 50000")

# --- group_size ---
NAMES+=("group4")
EXTRA_ARGS+=("--group_size 4")

NAMES+=("group16")
EXTRA_ARGS+=("--group_size 16")

echo "========================================="
echo " RepSurf Scale Sweep"
echo " Total runs: ${#NAMES[@]}"
echo "========================================="

for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"
    extra="${EXTRA_ARGS[$i]}"
    log_dir="repsurf_scale_${name}"

    echo ""
    echo ">>> [$name] Starting: $extra"
    echo ">>> $(date)"
    python3 tool/train.py --log_dir ${log_dir} ${BASE_ARGS} ${extra} 2>&1 | tee log/scale_${name}.log
    echo ">>> [$name] Finished: $(date)"
    echo "-----------------------------------------"
done

echo ""
echo "All RepSurf scale sweep runs completed."

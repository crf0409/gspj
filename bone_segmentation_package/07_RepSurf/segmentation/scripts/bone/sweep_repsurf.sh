#!/bin/bash
# RepSurf 超参搜索
# 基准: lr=0.006, weight_decay=1e-2, freeze_epoch=5, batch_size=32, lr_decay_epochs=[30,40]

cd "$(dirname "$0")/../.."
export PYTHONPATH=./
export TORCH_CUDA_ARCH_LIST="8.6"

BASE_ARGS="--dataset Bone --batch_size_val 32 --workers 8 --gpus 0 1 2 3 \
--model repsurf.repsurf_umb_ssg --optimizer AdamW --min_val 1 --epoch 50 \
--test_area 5 --lr_decay 0.1 --aug_scale --aug_rotate rot_z --aug_flip"

declare -a NAMES
declare -a EXTRA_ARGS

# --- 学习率 ---
NAMES+=("lr0.003")
EXTRA_ARGS+=("--learning_rate 0.003 --weight_decay 1e-2 --freeze_epoch 5 --lr_decay_epochs 30 40 --batch_size 32")

NAMES+=("lr0.012")
EXTRA_ARGS+=("--learning_rate 0.012 --weight_decay 1e-2 --freeze_epoch 5 --lr_decay_epochs 30 40 --batch_size 32")

# --- weight_decay ---
NAMES+=("wd0.001")
EXTRA_ARGS+=("--learning_rate 0.006 --weight_decay 1e-3 --freeze_epoch 5 --lr_decay_epochs 30 40 --batch_size 32")

NAMES+=("wd0.05")
EXTRA_ARGS+=("--learning_rate 0.006 --weight_decay 5e-2 --freeze_epoch 5 --lr_decay_epochs 30 40 --batch_size 32")

# --- freeze_epoch ---
NAMES+=("freeze0")
EXTRA_ARGS+=("--learning_rate 0.006 --weight_decay 1e-2 --freeze_epoch 0 --lr_decay_epochs 30 40 --batch_size 32")

NAMES+=("freeze10")
EXTRA_ARGS+=("--learning_rate 0.006 --weight_decay 1e-2 --freeze_epoch 10 --lr_decay_epochs 30 40 --batch_size 32")

# --- lr_decay_epochs 调度 ---
NAMES+=("decay2035")
EXTRA_ARGS+=("--learning_rate 0.006 --weight_decay 1e-2 --freeze_epoch 5 --lr_decay_epochs 20 35 --batch_size 32")

# --- 组合 ---
NAMES+=("combo1")
EXTRA_ARGS+=("--learning_rate 0.003 --weight_decay 5e-2 --freeze_epoch 10 --lr_decay_epochs 30 40 --batch_size 32")

NAMES+=("combo2")
EXTRA_ARGS+=("--learning_rate 0.012 --weight_decay 1e-3 --freeze_epoch 0 --lr_decay_epochs 20 35 --batch_size 32")

echo "========================================="
echo " RepSurf Hyperparameter Sweep"
echo " Total runs: ${#NAMES[@]}"
echo "========================================="

for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"
    extra="${EXTRA_ARGS[$i]}"
    log_dir="repsurf_sweep_${name}"

    echo ""
    echo ">>> [$name] Starting: $extra"
    echo ">>> $(date)"
    python3 tool/train.py --log_dir ${log_dir} ${BASE_ARGS} ${extra} 2>&1 | tee log/sweep_${name}.log
    echo ">>> [$name] Finished: $(date)"
    echo "-----------------------------------------"
done

echo ""
echo "All RepSurf sweep runs completed."

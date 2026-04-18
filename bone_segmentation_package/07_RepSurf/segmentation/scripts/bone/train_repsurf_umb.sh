#!/bin/bash

cd "$(dirname "$0")/../.."
export PYTHONPATH=./
export TORCH_CUDA_ARCH_LIST="8.6"

log_dir='repsurf_umb_bone_A5'

python3 tool/train.py --log_dir ${log_dir} --dataset Bone \
          --batch_size 32 \
          --batch_size_val 32 \
          --workers 8 \
          --gpus 0 \
          --model repsurf.repsurf_umb_ssg \
          --optimizer AdamW \
          --min_val 1 \
          --epoch 50 \
          --lr_decay_epochs 30 40 \
          --test_area 5 \
          --learning_rate 0.006 \
          --lr_decay 0.1 \
          --weight_decay 1e-2 \
          --freeze_epoch 5 \
          --aug_scale \
          --aug_rotate rot_z \
          --aug_flip

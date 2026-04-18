#!/bin/bash
BASE="/home/siton01/md0/crf/gspj"

echo ">>> [2/5] RepSurf (lr0.012) - retry"
cd $BASE/RepSurf/segmentation
export PYTHONPATH=./
export TORCH_CUDA_ARCH_LIST="8.6"
python3 tool/test_s3dis.py \
    --log_dir repsurf_sweep_lr0.012 \
    --data_dir ./data/bone_s3dis \
    --test_area 5 --gpu_id 0 \
    --model repsurf.repsurf_umb_ssg --visual \
    --batch_size_test 32 2>&1 || echo "  RepSurf FAILED"

echo ""
echo ">>> [3/5] Stratified Transformer (dpr0.1) - retry"
cd $BASE/Stratified-Transformer
set -f
python3 test.py --config config/bone/bone_stratified_transformer.yaml \
    model_path runs/sweep_dpr0.1/model/model_best.pth \
    save_folder runs/sweep_dpr0.1/test_result \
    test_gpu [0] 2>&1 || echo "  Stratified FAILED"
set +f

echo ""
echo ">>> [4/5] OctFormer - retry with eval_epoch=1"
cd $BASE/OctFormer
cat > configs/seg_bone_test.yaml << 'YAMLEOF'
SOLVER:
  gpu: 0,
  run: test
  logdir: logs/bone/octformer
  best_val: max:mIoU_part
  eval_epoch: 1
  ckpt_num: 50
  max_epoch: 100
  test_every_epoch: 2
  log_per_iter: 5
  weight_decay: 0.05
  type: adamw_attn
  lr: 0.002
  lr_type: step_warmup
  milestones: (60,85)
  port: 10002

DATA:
  train:
    name: scannet
    depth: 10
    full_depth: 2
    distort: False
    location: data/bone.npz/train
    filelist: data/bone.npz/bone_train.txt
    batch_size: 4
    shuffle: False
    num_workers: 2
  test:
    name: scannet
    depth: 10
    full_depth: 2
    distort: False
    max_npt: -1
    location: data/bone.npz/train
    filelist: data/bone.npz/bone_val.txt
    batch_size: 4
    shuffle: False
    num_workers: 2

MODEL:
  name: octsegformer_bone
  feature: NDP
  channel: 7
  nout: 3
  nempty: True
  interp: nearest
  sync_bn: False

LOSS:
  mask: -1
  num_class: 3
YAMLEOF
python3 segmentation.py --config configs/seg_bone_test.yaml 2>&1 || echo "  OctFormer FAILED"
rm -f configs/seg_bone_test.yaml

echo ""
echo ">>> [5/5] PointNeXt - retry"
cd $BASE/PointNeXt
CKPT="log/s3dis/s3dis-train-pointnext-s-bone-ngpus1-20260324-190744-MZGWeELtt6rLy2XJguZptg/checkpoint/s3dis-train-pointnext-s-bone-ngpus1-20260324-190744-MZGWeELtt6rLy2XJguZptg_ckpt_best.pth"
python3 examples/segmentation/main.py \
    --cfg cfgs/s3dis/pointnext-s-bone.yaml \
    mode=test save_pred=True \
    pretrained_path=$CKPT 2>&1 || echo "  PointNeXt FAILED"

echo ""
echo "All retries done at $(date)"

# RepSurf 使用说明

## 数据集
将骨骼数据集放在 `segmentation/data/bone_s3dis/` 目录下（npy格式）。

## 训练（基线）
```bash
cd segmentation
bash scripts/bone/train_repsurf_umb.sh
```
或手动：
```bash
cd segmentation
python3 tool/train.py --log_dir repsurf_umb_bone_A5 --dataset Bone \
  --batch_size 32 --batch_size_val 32 --workers 8 --gpus 0 \
  --model repsurf.repsurf_umb_ssg --optimizer AdamW \
  --epoch 50 --learning_rate 0.006 --lr_decay 0.1 --lr_decay_epochs 30 40 \
  --weight_decay 1e-2 --freeze_epoch 5 --test_area 5 \
  --aug_scale --aug_rotate rot_z --aug_flip
```

## 训练（调优最佳 lr=0.012, mIoU=85.88%）
```bash
cd segmentation
python3 tool/train.py --log_dir repsurf_sweep_lr0.012 --dataset Bone \
  --batch_size 32 --batch_size_val 32 --workers 8 --gpus 0 \
  --model repsurf.repsurf_umb_ssg --optimizer AdamW \
  --epoch 50 --learning_rate 0.012 --lr_decay 0.1 --lr_decay_epochs 30 40 \
  --weight_decay 1e-2 --freeze_epoch 5 --test_area 5 \
  --aug_scale --aug_rotate rot_z --aug_flip
```

## 测试
```bash
cd segmentation
python3 tool/test_s3dis.py --log_dir repsurf_sweep_lr0.012 \
  --data_dir ./data/bone_s3dis --test_area 5 --gpu_id 0 \
  --model repsurf.repsurf_umb_ssg --visual --batch_size_test 32
```

## 权重
- 调优最佳：`segmentation/log/PointAnalysis/log/Bone/repsurf_sweep_lr0.012/checkpoints/model_best.pth`
- 基线：`segmentation/log/PointAnalysis/log/Bone/repsurf_umb_bone_A5/checkpoints/model_best.pth`

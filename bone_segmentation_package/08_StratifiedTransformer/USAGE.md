# Stratified Transformer 使用说明

## 数据集
将骨骼数据集放在 `data/bone_s3dis/` 目录下（npy格式）。

## 训练（基线）
```bash
python3 train.py --config config/bone/bone_stratified_transformer.yaml
```

## 训练（调优最佳 dpr=0.1, mIoU=85.10%）
```bash
python3 train.py --config config/bone/bone_stratified_transformer.yaml \
  base_lr 0.006 weight_decay 0.05 drop_path_rate 0.1 \
  train_gpu [0] save_path runs/sweep_dpr0.1
```
多卡训练加 `train_gpu [0,1,2,3] sync_bn True`。

## 测试
```bash
python3 test.py --config config/bone/bone_stratified_transformer.yaml \
  model_path runs/sweep_dpr0.1/model/model_best.pth \
  save_folder runs/sweep_dpr0.1/test_result \
  test_gpu [0]
```

## 权重
- 调优最佳：`runs/sweep_dpr0.1/model/model_best.pth`
- 基线：`runs/bone_stratified_transformer/model/model_best.pth`

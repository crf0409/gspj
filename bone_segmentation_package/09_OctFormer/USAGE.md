# OctFormer 使用说明

## 数据集
OctFormer 使用 octree 格式数据，放在 `data/bone.npz/` 目录下。
包含：`bone_train.txt`、`bone_val.txt`、`train/` 目录。

## 训练
```bash
python3 segmentation.py --config configs/seg_bone.yaml
```

## 测试
修改 `configs/seg_bone.yaml` 中 `run: train` 改为 `run: test`，然后：
```bash
python3 segmentation.py --config configs/seg_bone.yaml
```

## 权重
`logs/bone/octformer/best_model.pth`

## 注意
OctFormer 在骨骼数据集上 mIoU 约 60%，是所有模型中最低的。

# KPConv 使用说明

## 数据集
将骨骼数据集放在 `data/bone_s3dis/` 目录下（npy格式）。
代码中 `datasets/BoneS3DIS.py` 内 `self.path = 'data/bone_s3dis'`。

## 训练
```bash
python train_BoneS3DIS.py
```
配置在 `datasets/BoneS3DIS.py` 的 `S3DISConfig` 类中修改。

## 测试
```bash
python test_models.py
```

## 权重
`results/Log_2026-03-27_13-52-37/checkpoints/current_chkp.tar`

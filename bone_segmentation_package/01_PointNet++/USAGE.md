# PointNet++ 使用说明

## 数据集
将骨骼数据集放在 `data/bone_s3dis/` 目录下（npy格式，每个文件7列：x,y,z,r,g,b,label）。
可从顶层 `dataset/bone_s3dis_raw/s3dis/` 复制。

## 训练
```bash
python train_bone_semseg.py --batch_size 16 --epoch 128 --learning_rate 0.001 --gpu 0 --test_area 5
```

## 测试
```bash
python test_semseg.py --log_dir bone_pointnet2 --num_point 4096 --gpu 0 --visual
```

## 权重
`log/sem_seg/bone_pointnet2/checkpoints/best_model.pth`

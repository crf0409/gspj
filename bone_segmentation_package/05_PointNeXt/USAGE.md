# PointNeXt 使用说明

## 数据集
将骨骼数据集放在 `data/S3DIS/s3disfull/` 目录下。
需要先用 PointNeXt 的数据处理流程将原始 npy 转为其内部格式。

## 编译 CUDA 扩展（首次使用必须）
```bash
cd openpoints/cpp/pointnet2_batch && python setup.py install
cd ../chamfer_dist && python setup.py install
cd ../emd && python setup.py install
```

## 训练
```bash
python examples/segmentation/main.py --cfg cfgs/s3dis/pointnext-s-bone.yaml
```

## 测试
```bash
CKPT=log/s3dis/.../checkpoint/..._ckpt_best.pth
python examples/segmentation/main.py --cfg cfgs/s3dis/pointnext-s-bone.yaml mode=test pretrained_path=$CKPT
```

## 权重
`log/s3dis/s3dis-train-pointnext-s-bone-ngpus1-.../checkpoint/..._ckpt_best.pth`

## 注意
PointNeXt 的测试推理管道存在数据格式兼容问题，直接 test 推理结果与训练时验证结果不一致，
建议使用训练脚本中的验证流程获取分割结果。

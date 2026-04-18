# PTv1 (Point Transformer V1) 独立项目

本文件夹是从 Pointcept 框架中提取的 PTv1 独立版本，包含完整的代码、权重、数据集和预测结果。

## 数据集
已包含在 `data/s3dis/` 目录下（Pointcept 处理格式）。
结构：`data/s3dis/Area_X/Room_Y/` 下含 `coord.npy`、`color.npy`、`segment.npy`。

## 训练
```bash
sh scripts/train.sh -d s3dis -c semseg-pt-v1-0-bone -n bone-ptv1 -g 1
```
或：
```bash
python tools/train.py \
  --config-file configs/s3dis/semseg-pt-v1-0-bone.py \
  --num-gpus 1 \
  --options save_path=exp/s3dis/bone-ptv1
```

## 测试
```bash
sh scripts/test.sh -d s3dis -n bone-ptv1 -w model_best -g 1
```
或：
```bash
python tools/test.py \
  --config-file configs/s3dis/semseg-pt-v1-0-bone.py \
  --num-gpus 1 \
  --options save_path=exp/s3dis/bone-ptv1 weight=exp/s3dis/bone-ptv1/model/model_best.pth
```

## 权重
`exp/s3dis/bone-ptv1/model/model_best.pth`

## 预测结果
- npy 格式：`exp/s3dis/bone-ptv1/result/Area_5-Room_*_pred.npy`
- PLY 点云：`predictions_ply/Area_5_Room_*.ply`（含 xyz + pred_label + gt_label）

## 依赖
见 `environment.yml`，核心依赖：
- Python 3.10, PyTorch 2.5.0 + CUDA 12.4
- torch-scatter, torch-sparse, torch-cluster, torch-geometric
- 编译 `libs/pointops`: `cd libs/pointops && python setup.py install`

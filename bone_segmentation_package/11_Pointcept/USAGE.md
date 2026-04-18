# Pointcept 框架使用说明
包含 5 个模型：SpUNet、PTv1、PTv3、HybridTM、Sonata

## 数据集
将处理后的数据放在 `data/s3dis/` 目录下。
结构：`data/s3dis/Area_X/Room_Y/` 下含 `coord.npy`、`color.npy`、`segment.npy`。
可从顶层 `dataset/bone_s3dis_processed/` 复制或软链接。

## 训练
```bash
# SpUNet
sh scripts/train.sh -d s3dis -c semseg-spunet-v1m1-0-bone -n bone-spunet -g 1

# PTv1
sh scripts/train.sh -d s3dis -c semseg-pt-v1-0-bone -n bone-ptv1 -g 1

# PTv3
sh scripts/train.sh -d s3dis -c semseg-pt-v3m1-1-rpe-bone -n bone-ptv3-rpe -g 1

# HybridTM
sh scripts/train.sh -d s3dis -c semseg-hybridTM-v1m1-0-bone -n bone-hybridTM -g 1

# Sonata
sh scripts/train.sh -d s3dis -c semseg-sonata-v1m1-0-bone -n bone-sonata -g 1
```

## 测试
```bash
# 通用格式 (替换 bone-xxx 为对应实验名)
sh scripts/test.sh -d s3dis -n bone-ptv3-rpe -w model_best -g 1
```
或直接调用：
```bash
python tools/test.py \
  --config-file configs/s3dis/semseg-pt-v3m1-1-rpe-bone.py \
  --num-gpus 1 \
  --options save_path=exp/s3dis/bone-ptv3-rpe weight=exp/s3dis/bone-ptv3-rpe/model/model_best.pth
```

## 各模型权重
| 模型 | 权重路径 |
|------|----------|
| SpUNet | `exp/s3dis/bone-spunet/model/model_best.pth` |
| PTv1 | `exp/s3dis/bone-ptv1/model/model_best.pth` |
| PTv3 | `exp/s3dis/bone-ptv3-rpe/model/model_best.pth` |
| HybridTM | `exp/s3dis/bone-hybridTM/model/model_best.pth` |
| Sonata | `exp/s3dis/bone-sonata/model/model_best.pth` |

## 配置文件
均在 `configs/s3dis/` 下，文件名含 `-bone` 后缀。

# HybridTM 使用说明

HybridTM 是 Pointcept 框架的一个变体，训练和测试通过 Pointcept 进行。

## 数据集
同 Pointcept，放在 `11_Pointcept/data/s3dis/` 目录下。

## 训练
```bash
cd ../11_Pointcept
sh scripts/train.sh -d s3dis -c semseg-hybridTM-v1m1-0-bone -n bone-hybridTM -g 1
```

## 测试
```bash
cd ../11_Pointcept
sh scripts/test.sh -d s3dis -n bone-hybridTM -w model_best -g 1
```

## 权重
`../11_Pointcept/exp/s3dis/bone-hybridTM/model/model_best.pth`

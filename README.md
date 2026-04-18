# gspj — Bone Point Cloud Semantic Segmentation Benchmark

Comprehensive multi-model benchmarking framework for 3D bone point cloud semantic segmentation, comparing 11 state-of-the-art methods.

## Overview

Benchmarks the following point cloud segmentation models on bone CT data:
- **HybridTM** — hybrid transformer
- **KPConv** — kernel point convolution
- **OctFormer** — octree-based transformer
- **PCM** — point cloud mamba
- And 7 additional baselines

## Requirements

```bash
# Per-model requirements differ — see each submodule
cd HybridTM && pip install -r requirements.txt
```

## Usage

```bash
# Data preprocessing
python convert_data.py

# Generate comparison figures
python generate_all_figures.py

# Build 9-model comparison report
python generate_9model_report.py
```

## Structure

```
gspj/
├── bone_segmentation_package/  # core pipeline
├── HybridTM/                    # model implementation
├── KPConv-PyTorch/              # model implementation
├── OctFormer/                   # model implementation
├── PCM/                         # model implementation
└── generate_9model_report.py    # benchmark report
```

## License

MIT

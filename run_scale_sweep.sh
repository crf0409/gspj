#!/bin/bash
# 尺度参数搜索: Stratified → RepSurf

echo "[$(date)] Starting scale parameter sweep"

# 1. Stratified Transformer
cd /home/siton01/md0/crf/gspj/Stratified-Transformer
bash scripts/sweep_bone_scale.sh

# 2. RepSurf
cd /home/siton01/md0/crf/gspj/RepSurf/segmentation
bash scripts/bone/sweep_repsurf_scale.sh

echo "[$(date)] All scale sweeps completed."

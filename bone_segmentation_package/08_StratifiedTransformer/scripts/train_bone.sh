#!/bin/bash

cd "$(dirname "$0")/.."

python3 train.py --config config/bone/bone_stratified_transformer.yaml

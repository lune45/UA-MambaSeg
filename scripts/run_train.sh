#!/bin/bash
# Train UA-MambaSeg on WORD or ACDC dataset
set -e

CONFIG=${1:-"configs/word.yaml"}
GPU=${2:-0}

echo "=== Training UA-MambaSeg ==="
echo "Config: ${CONFIG}"
echo "GPU: ${GPU}"

CUDA_VISIBLE_DEVICES=${GPU} python train.py \
    --config ${CONFIG} \
    --seed 42

echo "=== Training Complete ==="

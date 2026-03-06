#!/bin/bash
# Evaluate UA-MambaSeg on test set
set -e

CONFIG=${1:-"configs/word.yaml"}
CKPT=${2:-"checkpoints/word/best_model.pth"}
GPU=${3:-0}

echo "=== Evaluating UA-MambaSeg ==="
echo "Config: ${CONFIG}"
echo "Checkpoint: ${CKPT}"

CUDA_VISIBLE_DEVICES=${GPU} python evaluate.py \
    --config ${CONFIG} \
    --checkpoint ${CKPT} \
    --save_predictions

echo "=== Evaluation Complete ==="

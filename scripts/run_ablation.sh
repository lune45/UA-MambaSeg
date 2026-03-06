#!/bin/bash
# Run all ablation experiments sequentially
set -e

DATASET=${1:-"word"}
GPU=${2:-0}
CONFIG="configs/${DATASET}.yaml"

ABLATIONS=("full" "abl_1" "abl_2" "abl_3" "abl_4" "abl_5")

echo "=== Running Ablation Studies on ${DATASET} ==="

for ABL in "${ABLATIONS[@]}"; do
    echo ""
    echo ">>> Experiment: ${ABL}"
    CUDA_VISIBLE_DEVICES=${GPU} python train.py \
        --config ${CONFIG} \
        --ablation ${ABL} \
        --seed 42 \
        --suffix "_${ABL}"

    CKPT="checkpoints/${DATASET}_${ABL}/best_model.pth"
    CUDA_VISIBLE_DEVICES=${GPU} python evaluate.py \
        --config ${CONFIG} \
        --checkpoint ${CKPT} \
        --ablation ${ABL} \
        --output_dir "results/${DATASET}_${ABL}"
    echo ">>> Done: ${ABL}"
done

echo ""
echo "=== All Ablation Experiments Complete ==="

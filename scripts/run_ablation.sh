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
    python train.py \
        --config ${CONFIG} \
        --ablation ${ABL} \
        --seed 42 \
        --gpu ${GPU}

    CKPT="experiments/${DATASET}/ablation_${ABL}/checkpoints/best_model.pth"
    python evaluate.py \
        --config ${CONFIG} \
        --checkpoint ${CKPT} \
        --ablation ${ABL} \
        --output_dir "results/${DATASET}/ablation" \
        --gpu ${GPU}
    echo ">>> Done: ${ABL}"
done

echo ""
echo "=== All Ablation Experiments Complete ==="

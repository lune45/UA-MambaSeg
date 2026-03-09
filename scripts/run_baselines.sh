#!/bin/bash
# Run all baseline and main model experiments
set -e

DATASET=${1:-"word"}
GPU=${2:-0}
CONFIG="configs/${DATASET}.yaml"

MODELS=("unet_fullsup" "unet_parce" "vmamba_fullsup" "ua_mambaseg")

echo "=== Running All Models on ${DATASET} ==="

for MODEL in "${MODELS[@]}"; do
    echo ""
    echo ">>> Training: ${MODEL}"
    python train.py \
        --config ${CONFIG} \
        --model ${MODEL} \
        --seed 42 \
        --gpu ${GPU}

    CKPT="experiments/${DATASET}/${MODEL}/checkpoints/best_model.pth"
    echo ">>> Evaluating: ${MODEL}"
    python evaluate.py \
        --config ${CONFIG} \
        --checkpoint ${CKPT} \
        --model ${MODEL} \
        --output_dir "results/${DATASET}/comparison" \
        --save_vis \
        --gpu ${GPU}
    echo ">>> Done: ${MODEL}"
done

# Export combined LaTeX table
echo ""
echo ">>> Generating comparison table..."
python evaluate.py \
    --config ${CONFIG} \
    --checkpoint "experiments/${DATASET}/ua_mambaseg/checkpoints/best_model.pth" \
    --output_dir "results/${DATASET}/comparison" \
    --export_table \
    --gpu ${GPU}

echo ""
echo "=== All Baseline Experiments Complete ==="
echo "Results: results/${DATASET}/comparison/"

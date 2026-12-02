# UA-MambaSeg

**Uncertainty-Aware Diverse-Scan Mamba for Scribble-Supervised Medical Image Segmentation**

Undergraduate thesis project by **Xi Zhu**, Beijing University of Technology, 2026. Advised by **Peng Chang**.

UA-MambaSeg segments 16 abdominal organs in CT scans using sparse scribble annotations for training. The thesis asks whether two branches that scan the same image in different directions can provide a useful uncertainty signal for pseudo-labeling.

Dataset · Repository evaluation snapshot · Example predictions · Run notes

## Method

1. **Diverse-scan branches.** The main VMamba branch scans horizontally and vertically. An auxiliary branch scans along the two diagonal directions. Each branch has its own U-Net-style decoder. Inference uses the main branch.
2. **Uncertainty estimation.** The model averages the branches’ class probabilities and uses normalized entropy to estimate pixel-level confidence.
3. **Affinity-based label propagation.** Decoder features define pairwise similarities that spread sparse scribble labels to unannotated pixels. The refined pseudo-labels combine propagated labels with model predictions. The thesis variant uses model predictions for the esophagus and adrenal gland where low-resolution propagation was unreliable.
4. **Training objective.** Partial cross-entropy supervises annotated pixels. Confidence-weighted pseudo-label, consistency, and diversity losses guide training on the remaining region. The pseudo-label loss ramps up over training.

## Thesis results

The thesis used the official WORD split of **100 training and 20 validation CT volumes**. Training used the official scribbles, and dense masks were used for validation. The model processed 2D axial slices cropped to 256 × 256 after per-volume intensity normalization. The official test set was outside the thesis evaluation.

| WORD validation metric | Mean across 16 organs |
| --- | --- |
| Dice ↑ | **72.8%** |
| Normalized surface distance ↑ | 57.7% |
| 95th-percentile Hausdorff distance ↓ | 22.28 mm |
| Average surface distance ↓ | 9.51 mm |

The left kidney, right kidney, spleen, stomach, and bladder each exceeded 85% Dice. The esophagus (27.7%) and adrenal gland (40.2%) had the lowest Dice scores. Sparse scribble coverage and the absence of cross-slice context remain limitations. In the thesis comparison of two label-propagation variants, esophagus Dice increased from 0.8% to 27.7% and adrenal Dice from 27.6% to 40.2%. This was an internal comparison on WORD validation.

### Repository snapshot

The checked-in evaluation report documents a separate WORD validation run with **67.1% mean Dice**. The metrics JSON and visualizations belong to that run. Checkpoints and dataset files are stored separately.

## Run the code

The thesis used PyTorch 2.5.1 and an NVIDIA RTX 3090. Set up Python 3.10, then install a CUDA-compatible PyTorch build and compatible `mamba-ssm` and `causal-conv1d` packages for your environment. Install the repository dependencies:

```bash
python -m pip install -r requirements.txt
```

Download WORD through the official dataset repository. Unpack the dataset under `data/WORD/` with its original training images, dense masks, and scribbles, plus the validation images and masks. Convert the volumes to HDF5 and train:

```bash
python scripts/preprocess_word.py --data_root ./data/WORD --target_size 256
python train.py --config configs/word.yaml --seed 42 --gpu 0
```

Use the actual timestamped run directory printed by training. Replace `<run-directory>` in the commands below with the directory name under `experiments/word/`:

```bash
checkpoint="experiments/word/<run-directory>/checkpoints/best_model.pth"

python evaluate.py --config configs/word.yaml --checkpoint "$checkpoint" \
  --output_dir results/word/ua_mambaseg --save_vis --num_vis 30 --gpu 0

python predict.py --config configs/word.yaml --checkpoint "$checkpoint" \
  --input data/WORD/imagesVal/word_0001.nii.gz --output predictions

python demo_gradio.py --config configs/word.yaml --checkpoint "$checkpoint"
```

The Gradio demo runs locally. The evaluation command writes metrics and example overlays. To train a comparison model, use `--model unet_fullsup`, `--model unet_parce`, or `--model vmamba_fullsup`. To train a method variant, use `--ablation same_scan`, `no_uem`, `no_alp`, `no_rampup`, or `single_branch` as the value of `--ablation`. Use the timestamped checkpoint for each evaluation.

## Code and references

| Path | Purpose |
| --- | --- |
| `models/` | VMamba branches, uncertainty estimation, and affinity-based label propagation |
| `losses/` | Scribble supervision and auxiliary training losses |
| `configs/word.yaml` | WORD model, training, and data settings |
| `train.py` and `evaluate.py` | Training and validation |
| `predict.py` and `demo_gradio.py` | Inference and local demo |

If you reference this work, cite it as the **UA-MambaSeg undergraduate thesis project** by Xi Zhu, Beijing University of Technology, 2026, and link to this repository.

The implementation builds on VMamba, Mamba, and the WORD dataset.

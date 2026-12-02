# UA-MambaSeg

**Uncertainty-Aware Diverse-Scan Mamba for Scribble-Supervised Medical Image Segmentation**

Undergraduate thesis project by **Xi Zhu**, Beijing University of Technology, 2026. Advised by **Peng Chang**.

UA-MambaSeg segments 16 abdominal organs in CT scans using sparse scribble annotations for training. The thesis investigates whether two branches that scan the same image in different directions can provide a useful uncertainty signal for pseudo-labeling.

[WORD dataset](https://github.com/HiLab-git/WORD) · [Evaluation report](output/0323_1219_ua_mambaseg/REPORT.md) · [Example predictions](output/0323_1219_ua_mambaseg/eval/visualizations) · [Run notes](FINAL_RUN.md)

## Architecture

![UA-MambaSeg architecture showing the student and auxiliary VMamba branches, uncertainty estimation, affinity-based label propagation, and training losses](ua-mambaseg.png)

*Both branches contribute to training. The horizontal–vertical student branch produces the segmentation at inference.*

1. **Diverse-scan branches.** The student branch scans horizontally and vertically. The auxiliary branch scans along the two diagonal directions. Each VMamba encoder has a separate U-Net-style decoder.
2. **Uncertainty estimation.** The model averages the two branches' class probabilities and uses normalized entropy to estimate pixel-level uncertainty. Confidence is one minus the uncertainty.
3. **Affinity-based label propagation.** Decoder features define pairwise similarities for spreading scribble labels to unannotated pixels. The method combines propagated labels with model predictions to form refined pseudo-labels. For the esophagus and adrenal gland, the thesis variant uses model predictions where low-resolution propagation was unreliable.
4. **Training objective.** Partial cross-entropy supervises labeled scribble pixels. The training objective also includes confidence-weighted pseudo-label supervision, consistency regularization, and diversity regularization. The pseudo-label loss weight increases gradually during training.

## Thesis Results

The thesis used the official WORD split of **100 training and 20 validation CT volumes**. Training used official scribble annotations, and validation used dense reference masks. The model processed 2D axial slices cropped to 256 × 256 after per-volume intensity normalization. The official test set was outside the thesis evaluation.

| WORD validation metric | Mean across 16 organs |
| --- | ---: |
| Dice ↑ | **72.8%** |
| Normalized surface distance ↑ | 57.7% |
| 95th-percentile Hausdorff distance ↓ | 22.28 mm |
| Average surface distance ↓ | 9.51 mm |

The kidneys, spleen, stomach, and bladder each exceeded 85% Dice. The esophagus and adrenal gland had the lowest scores at 27.7% and 40.2%, respectively. In an internal comparison of two label-propagation variants, esophagus Dice increased from 0.8% to 27.7% and adrenal Dice from 27.6% to 40.2%. Very sparse annotations and the absence of cross-slice context remain limitations.

### Repository Evaluation Snapshot

The checked-in [evaluation report](output/0323_1219_ua_mambaseg/REPORT.md) documents a separate WORD validation run with **67.1% mean Dice**. The [per-organ metrics](output/0323_1219_ua_mambaseg/eval/ua_mambaseg_results.json) and [example predictions](output/0323_1219_ua_mambaseg/eval/visualizations) are from that run. Checkpoints and dataset files are stored separately.

## Run the Code

### 1. Set up the environment

The thesis experiments used PyTorch 2.5.1 on an NVIDIA RTX 3090. Use Python 3.10 and install a CUDA-compatible PyTorch build with compatible versions of `mamba-ssm` and `causal-conv1d`. Then install the repository dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Prepare the data and train

Download [WORD](https://github.com/HiLab-git/WORD) and unpack it under `data/WORD/`. Keep the original training images, dense masks, and scribbles, along with the validation images and masks.

```bash
python scripts/preprocess_word.py --data_root ./data/WORD --target_size 256
python train.py --config configs/word.yaml --seed 42 --gpu 0
```

### 3. Evaluate, predict, or launch the demo

Replace `<run-directory>` with the timestamped directory name printed during training.

```bash
checkpoint="experiments/word/<run-directory>/checkpoints/best_model.pth"

python evaluate.py --config configs/word.yaml --checkpoint "$checkpoint" \
  --output_dir results/word/ua_mambaseg --save_vis --num_vis 30 --gpu 0

python predict.py --config configs/word.yaml --checkpoint "$checkpoint" \
  --input data/WORD/imagesVal/word_0001.nii.gz --output predictions

python demo_gradio.py --config configs/word.yaml --checkpoint "$checkpoint"
```

For comparison models, pass `unet_fullsup`, `unet_parce`, or `vmamba_fullsup` to `--model`. For ablations, pass `same_scan`, `no_uem`, `no_alp`, `no_rampup`, or `single_branch` to `--ablation`. Evaluate each run with its own timestamped checkpoint.

## Repository Layout

| Path | Purpose |
| --- | --- |
| [`models/`](models) | VMamba branches, uncertainty estimation, and affinity-based label propagation |
| [`losses/`](losses) | Scribble supervision and auxiliary training losses |
| [`configs/word.yaml`](configs/word.yaml) | WORD model, training, and data settings |
| [`train.py`](train.py) and [`evaluate.py`](evaluate.py) | Training and validation |
| [`predict.py`](predict.py) and [`demo_gradio.py`](demo_gradio.py) | Inference and local demo |
| [`FINAL_RUN.md`](FINAL_RUN.md) | Run notes and artifact locations |

## Citation and Acknowledgments

If you reference this work, cite it as the **UA-MambaSeg undergraduate thesis project** by Xi Zhu, Beijing University of Technology, 2026, and link to this repository.

This implementation builds on [VMamba](https://github.com/MzeroMiko/VMamba), [Mamba](https://github.com/state-spaces/mamba), and the [WORD dataset](https://github.com/HiLab-git/WORD).

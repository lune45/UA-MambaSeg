"""
Single-image inference script for UA-MambaSeg.

Usage:
    python predict.py --config configs/word.yaml \
                      --checkpoint checkpoints/word/best_model.pth \
                      --input path/to/image.nii.gz \
                      --output predictions/
"""

import os
import argparse

import numpy as np
import torch
import nibabel as nib
import cv2
import yaml

from models.ua_mambaseg import UAMambaSeg
from utils.visualize import visualize_segmentation


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def preprocess_slice(image_slice, input_size=(256, 256)):
    """Preprocess a single 2D slice for inference.

    Args:
        image_slice: 2D numpy array.
        input_size: (H, W) target size.

    Returns:
        Tensor [1, 1, H, W] ready for model input.
    """
    img = image_slice.astype(np.float32)
    mean, std = img.mean(), img.std() + 1e-8
    img = (img - mean) / std

    img = cv2.resize(img, (input_size[1], input_size[0]),
                     interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    return tensor, (mean, std)


def main():
    parser = argparse.ArgumentParser(description='UA-MambaSeg Inference')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True, help='NIfTI or PNG image path')
    parser.add_argument('--output', type=str, default='predictions')
    parser.add_argument('--save_overlay', action='store_true')
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_cfg = cfg['model']
    # 与 train.py / evaluate.py 一致（默认 dual_branch=True）
    model = UAMambaSeg(
        in_channels=1,
        num_classes=model_cfg['num_classes'],
        encoder_channels=model_cfg['encoder_channels'],
        drop_rate=model_cfg.get('drop_rate', 0.1),
        affinity_temperature=cfg['loss'].get('affinity_temperature', 0.1),
        ignore_index=cfg['data'].get('ignore_index', 255),
    )

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    input_size = tuple(model_cfg.get('input_size', [256, 256]))
    os.makedirs(args.output, exist_ok=True)

    if args.input.endswith(('.nii', '.nii.gz')):
        nii = nib.load(args.input)
        volume = nii.get_fdata().astype(np.float32)

        if volume.ndim == 3:
            pred_vol = np.zeros(volume.shape, dtype=np.uint8)
            for d in range(volume.shape[2]):
                sl = volume[:, :, d]
                tensor, _ = preprocess_slice(sl, input_size)
                tensor = tensor.to(device)

                with torch.no_grad():
                    pred = model.inference(tensor)  # [1, H, W]

                pred_np = pred[0].cpu().numpy().astype(np.uint8)
                pred_np = cv2.resize(pred_np, (sl.shape[1], sl.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                pred_vol[:, :, d] = pred_np

            out_nii = nib.Nifti1Image(pred_vol, nii.affine, nii.header)
            out_path = os.path.join(args.output, 'prediction.nii.gz')
            nib.save(out_nii, out_path)
            print(f"Saved prediction to: {out_path}")
    else:
        img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {args.input}")

        tensor, _ = preprocess_slice(img, input_size)
        tensor = tensor.to(device)

        with torch.no_grad():
            pred = model.inference(tensor)

        pred_np = pred[0].cpu().numpy().astype(np.uint8)
        pred_np = cv2.resize(pred_np, (img.shape[1], img.shape[0]),
                             interpolation=cv2.INTER_NEAREST)

        out_path = os.path.join(args.output, 'prediction.png')
        cv2.imwrite(out_path, pred_np)
        print(f"Saved prediction to: {out_path}")

        if args.save_overlay:
            vis = visualize_segmentation(
                image=img,
                gt_label=np.zeros_like(pred_np),
                pred_label=pred_np,
                num_classes=model_cfg['num_classes'],
                save_path=os.path.join(args.output, 'overlay.png'),
            )


if __name__ == '__main__':
    main()

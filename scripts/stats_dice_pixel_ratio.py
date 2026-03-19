"""
Load best_model.pth, compute per-organ Dice and average pixel ratio on validation set.
Output: organ_name | Dice | avg_pixel_ratio% | num_slices_with_GT
"""
import os
import sys
import argparse
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.ua_mambaseg import UAMambaSeg
from data.dataset import WORDDatasetH5
from data.augmentation import get_val_transforms

WORD_CLASS_NAMES = [
    'background', 'liver', 'spleen', 'left_kidney', 'right_kidney',
    'stomach', 'gallbladder', 'esophagus', 'pancreas', 'duodenum',
    'colon', 'intestine', 'adrenal', 'rectum', 'bladder',
    'head_of_femur_L', 'head_of_femur_R',
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/word.yaml')
    p.add_argument('--checkpoint', required=True, help='path to best_model.pth')
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    mc = cfg['model']
    nc = mc['num_classes']

    model = UAMambaSeg(
        in_channels=1, num_classes=nc, encoder_channels=mc['encoder_channels'],
        drop_rate=0.0,
        affinity_temperature=cfg['loss'].get('affinity_temperature', 0.1),
        ignore_index=cfg['data'].get('ignore_index', 255),
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    tf = get_val_transforms({
        'input_size': mc.get('input_size', [256, 256]),
        'augmentation': cfg.get('augmentation', {}),
    })
    dr = cfg['data']['data_root']
    h5_val = os.path.join(dr, 'processed_h5', 'val')
    ds = WORDDatasetH5(data_root=dr, split='val', num_classes=nc, transform=tf)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    # Per-class accumulators
    dice_sum = {c: 0.0 for c in range(1, nc)}
    dice_cnt = {c: 0 for c in range(1, nc)}
    pixel_ratio_sum = {c: 0.0 for c in range(1, nc)}
    pixel_ratio_cnt = {c: 0 for c in range(1, nc)}
    gt_slice_cnt = {c: 0 for c in range(1, nc)}

    total_pixels = 256 * 256

    with torch.no_grad():
        for batch in loader:
            img = batch['image'].to(device)
            lbl = batch['label'].numpy()
            pred = model.inference(img).cpu().numpy()

            B = lbl.shape[0]
            for b in range(B):
                lb = lbl[b]
                pb = pred[b]
                for c in range(1, nc):
                    tc = (lb == c)
                    pc = (pb == c)
                    gt_pixels = tc.sum()
                    if gt_pixels > 0:
                        gt_slice_cnt[c] += 1
                        dice = 2.0 * (pc & tc).sum() / (pc.sum() + tc.sum() + 1e-8)
                        dice_sum[c] += dice
                        dice_cnt[c] += 1
                        ratio = gt_pixels / total_pixels
                        pixel_ratio_sum[c] += ratio
                        pixel_ratio_cnt[c] += 1

    print("organ_name | Dice | avg_pixel_ratio% | num_slices_with_GT")
    print("-" * 55)
    for c in range(1, nc):
        name = WORD_CLASS_NAMES[c]
        d = dice_sum[c] / max(dice_cnt[c], 1)
        pr = pixel_ratio_sum[c] / max(pixel_ratio_cnt[c], 1) * 100
        n = gt_slice_cnt[c]
        print(f"{name:<22} | {d:.2%} | {pr:.2f}% | {n}")


if __name__ == '__main__':
    main()

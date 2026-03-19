"""
Fast version: use existing eval JSON for Dice, compute pixel ratio from val h5 (no model).
Usage: python scripts/stats_dice_pixel_ratio_fast.py --results output/.../eval/ua_mambaseg_results.json
"""
import os
import json
import argparse
import numpy as np
import h5py

WORD_CLASS_NAMES = [
    'background', 'liver', 'spleen', 'left_kidney', 'right_kidney',
    'stomach', 'gallbladder', 'esophagus', 'pancreas', 'duodenum',
    'colon', 'intestine', 'adrenal', 'rectum', 'bladder',
    'head_of_femur_L', 'head_of_femur_R',
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='output/0313_2035_ua_mambaseg/eval/ua_mambaseg_results.json',
                   help='path to ua_mambaseg_results.json')
    p.add_argument('--data_root', default='data/WORD')
    args = p.parse_args()

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_path = os.path.join(base, args.results)
    h5_val = os.path.join(base, args.data_root, 'processed_h5', 'val')

    with open(results_path) as f:
        data = json.load(f)

    nc = 17
    total_pixels = 256 * 256

    pixel_ratio_sum = {c: 0.0 for c in range(1, nc)}
    pixel_ratio_cnt = {c: 0 for c in range(1, nc)}
    gt_slice_cnt = {c: 0 for c in range(1, nc)}

    h5_files = sorted(f for f in os.listdir(h5_val) if f.endswith('.h5'))
    for fname in h5_files:
        with h5py.File(os.path.join(h5_val, fname), 'r') as f:
            lbl = f['label'][:]
        for d in range(lbl.shape[0]):
            sl = lbl[d]
            for c in range(1, nc):
                gt_px = (sl == c).sum()
                if gt_px > 0:
                    gt_slice_cnt[c] += 1
                    pixel_ratio_sum[c] += gt_px / total_pixels
                    pixel_ratio_cnt[c] += 1

    # JSON keys: liver, spleen, left_kidney, right_kidney, stomach, gallbladder,
    # esophagus, pancreas, duodenum, colon, intestine, adrenal, rectum, bladder,
    # head_of_femur_L, head_of_femur_R
    json_keys = [
        None, 'liver', 'spleen', 'left_kidney', 'right_kidney', 'stomach',
        'gallbladder', 'esophagus', 'pancreas', 'duodenum', 'colon', 'intestine',
        'adrenal', 'rectum', 'bladder', 'head_of_femur_L', 'head_of_femur_R',
    ]

    print("organ_name | Dice | avg_pixel_ratio% | num_slices_with_GT")
    print("-" * 60)
    for c in range(1, nc):
        name = WORD_CLASS_NAMES[c]
        key = json_keys[c]
        dice = data.get(key, {}).get('dice', 0) if key else 0
        pr = pixel_ratio_sum[c] / max(pixel_ratio_cnt[c], 1) * 100
        n = gt_slice_cnt[c]
        print(f"{name:<22} | {dice:.2%} | {pr:.2f}% | {n}")


if __name__ == '__main__':
    main()

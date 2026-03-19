"""
Diagnostic A: Confirm scribble source
Diagnostic B: Scribble coverage statistics (GT vs scribble per class)
"""
import os
import sys
import numpy as np
import h5py

H5_TRAIN = os.path.join(os.path.dirname(__file__), '..', 'data', 'WORD', 'processed_h5', 'train')
H5_TRAIN = os.path.normpath(H5_TRAIN)
SCR_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'WORD', 'scribblesTr')
SCR_DIR = os.path.normpath(SCR_DIR)
NUM_CLASSES = 17

CLASS_NAMES = {
    0: 'background', 1: 'liver', 2: 'spleen', 3: 'left_kidney', 4: 'right_kidney',
    5: 'stomach', 6: 'gallbladder', 7: 'esophagus', 8: 'pancreas', 9: 'duodenum',
    10: 'colon', 11: 'intestine', 12: 'adrenal', 13: 'rectum', 14: 'bladder',
    15: 'left_femoral_head', 16: 'right_femoral_head',
}

def main():
    print("=" * 70)
    print("Diagnostic A: Scribble Source")
    print("=" * 70)

    # 1. Where does training load scribbles from?
    print("\n1. Training uses WORDDatasetH5 -> reads from processed_h5/train/*.h5")
    print("   H5 files contain pre-baked 'scribble' key (written by preprocess_word.py)")
    print("   preprocess_word.py source: scribblesTr/{fname}.nii.gz if exists, else all 255\n")

    # 2. Check if scribblesTr exists and has files
    if os.path.isdir(SCR_DIR):
        nii_files = sorted(f for f in os.listdir(SCR_DIR) if f.endswith('.nii.gz'))
        print(f"2. scribblesTr exists: {SCR_DIR}")
        print(f"   Files: {len(nii_files)} .nii.gz")
        if nii_files:
            print(f"   First 3: {nii_files[:3]}")
    else:
        print(f"2. scribblesTr NOT FOUND: {SCR_DIR}")
        print("   -> preprocess would have written all 255 (no scribble) to h5!")

    # 3. First training sample - trace back to source
    if not os.path.isdir(H5_TRAIN):
        print(f"\n3. H5 train dir not found: {H5_TRAIN}")
        return

    h5_files = sorted(f for f in os.listdir(H5_TRAIN) if f.endswith('.h5'))
    first_h5 = os.path.join(H5_TRAIN, h5_files[0])
    base = h5_files[0].replace('.h5', '')
    scr_nii_path = os.path.join(SCR_DIR, base + '.nii.gz')

    print(f"\n3. First training sample:")
    print(f"   H5 file:  {first_h5}")
    print(f"   Slice:    0 (first slice)")
    print(f"   Scribble source (preprocess): scribblesTr/{base}.nii.gz")
    print(f"   That file exists: {os.path.exists(scr_nii_path)}")

    # Quick check: does h5 scribble look like official or generated?
    with h5py.File(first_h5, 'r') as f:
        scr = f['scribble'][0]
        lbl = f['label'][0]
    uniq_scr = np.unique(scr)
    uniq_lbl = np.unique(lbl)
    n_scr_px = (scr != 255).sum()
    n_lbl_px = (lbl > 0).sum()
    print(f"   First slice: scribble unique vals {uniq_scr[:10]}... (255=ignore)")
    print(f"   First slice: scribble organ pixels: {n_scr_px}, label organ pixels: {n_lbl_px}")
    if n_scr_px == 0 and n_lbl_px > 0:
        print("   WARNING: Slice has GT but NO scribble (all 255) - possible fallback!")
    elif n_scr_px > 0:
        print("   -> Scribble present (likely from official scribblesTr)")

    # Diagnostic B
    print("\n" + "=" * 70)
    print("Diagnostic B: Scribble Coverage (per class, all 2D slices)")
    print("=" * 70)
    print("Metric: For each class c, count slices where GT has c vs scribble has c")
    print("       Coverage = slices_with_scribble / slices_with_GT\n")

    gt_slices = {c: 0 for c in range(NUM_CLASSES)}
    scr_slices = {c: 0 for c in range(NUM_CLASSES)}

    for fname in h5_files:
        fpath = os.path.join(H5_TRAIN, fname)
        with h5py.File(fpath, 'r') as f:
            lbl_vol = f['label'][:]
            scr_vol = f['scribble'][:]
        D = lbl_vol.shape[0]
        for d in range(D):
            lbl_sl = lbl_vol[d]
            scr_sl = scr_vol[d]
            for c in range(1, NUM_CLASSES):
                if (lbl_sl == c).any():
                    gt_slices[c] += 1
                if (scr_sl == c).any():
                    scr_slices[c] += 1

    print(f"{'Class':>4} {'Name':<22} {'GT slices':>12} {'Scr slices':>12} {'Coverage':>10}")
    print("-" * 62)

    for c in range(1, NUM_CLASSES):
        gt_n = gt_slices[c]
        scr_n = scr_slices[c]
        cov = scr_n / gt_n if gt_n > 0 else 0.0
        name = CLASS_NAMES.get(c, f'c{c}')
        warn = " <- LOW!" if gt_n > 0 and cov < 0.5 else ""
        print(f"{c:>4} {name:<22} {gt_n:>12} {scr_n:>12} {cov*100:>9.1f}%{warn}")

    # Focus on small organs
    print("\n--- Focus: esophagus(7), adrenal(12), duodenum(9) ---")
    for c in [7, 9, 12]:
        gt_n = gt_slices[c]
        scr_n = scr_slices[c]
        cov = scr_n / gt_n if gt_n > 0 else 0.0
        name = CLASS_NAMES.get(c, f'c{c}')
        print(f"  {name}: GT={gt_n} slices, Scribble={scr_n} slices, Coverage={cov*100:.1f}%")


if __name__ == '__main__':
    main()

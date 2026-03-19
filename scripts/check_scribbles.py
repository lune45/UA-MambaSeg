"""
Scribble coverage diagnostic for WORD dataset.

Loads the first 50 2D training slices (from h5 files) and reports:
- Per-class scribble pixel counts and coverage across samples
- Warnings for classes with zero scribble coverage
- Extra detail for small organs: esophagus(class 6), adrenal(class 10/11), duodenum(class 8)
"""

import os
import sys
import numpy as np
import h5py

H5_TRAIN_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'WORD', 'processed_h5', 'train')
H5_TRAIN_DIR = os.path.normpath(H5_TRAIN_DIR)

IGNORE_INDEX = 255
NUM_CLASSES = 17
N_VOLS = 50  # number of 3D volumes to inspect

# WORD organ class names (0=background, 1-16=organs)
CLASS_NAMES = {
    0:  'background',
    1:  'liver',
    2:  'spleen',
    3:  'left_kidney',
    4:  'right_kidney',
    5:  'stomach',
    6:  'gallbladder',
    7:  'esophagus',
    8:  'pancreas',
    9:  'duodenum',
    10: 'colon',
    11: 'intestine',
    12: 'adrenal',
    13: 'rectum',
    14: 'bladder',
    15: 'left_femoral_head',
    16: 'right_femoral_head',
}

# classes considered "small organs" for extra reporting
SMALL_ORGANS = {7: 'esophagus', 9: 'duodenum', 12: 'adrenal'}

RED   = '\033[91m'
YELLOW= '\033[93m'
GREEN = '\033[92m'
RESET = '\033[0m'
BOLD  = '\033[1m'


def collect_volumes(h5_dir, n_vols):
    """Load scribble volumes (3D) for n_vols training cases."""
    files = sorted(f for f in os.listdir(h5_dir) if f.endswith('.h5'))
    volumes = []
    for fname in files[:n_vols]:
        fpath = os.path.join(h5_dir, fname)
        with h5py.File(fpath, 'r') as h5:
            scr_vol = h5['scribble'][:]
        volumes.append((fname, scr_vol))
    return volumes


def main():
    if not os.path.isdir(H5_TRAIN_DIR):
        print(f"ERROR: h5 train dir not found: {H5_TRAIN_DIR}")
        sys.exit(1)

    print(f"Loading {N_VOLS} volumes (3D) from: {H5_TRAIN_DIR}")
    volumes = collect_volumes(H5_TRAIN_DIR, N_VOLS)
    actual_n = len(volumes)
    print(f"Loaded {actual_n} volumes\n")

    # NOTE: Scribbles are sparse skeleton lines.
    # Metric: for each class, what fraction of VOLUMES have >=1 scribble pixel?
    # Also report: total px per volume (averaged) and slices-with-scribble ratio.

    # vol_has_class[c] = list of bool (one per volume)
    vol_has_class  = {c: [] for c in range(NUM_CLASSES)}
    vol_total_px   = {c: [] for c in range(NUM_CLASSES)}  # total px in entire 3D volume
    vol_slice_frac = {c: [] for c in range(NUM_CLASSES)}  # fraction of slices that have any scribble

    for fname, scr_vol in volumes:
        D = scr_vol.shape[0]
        for c in range(NUM_CLASSES):
            total_px = int((scr_vol == c).sum())
            slices_with = sum(1 for z in range(D) if (scr_vol[z] == c).any())
            vol_has_class[c].append(total_px > 0)
            vol_total_px[c].append(total_px)
            vol_slice_frac[c].append(slices_with / D)

    # --- Table: per-class 3D coverage ---
    print(f"{BOLD}{'Cls':>3}  {'Name':<22} {'Vol cov':>8}  {'Avg px/vol':>11}  {'Slices w/ scr':>14}{RESET}")
    print("-" * 65)

    for c in range(NUM_CLASSES):
        has = np.array(vol_has_class[c])
        px  = np.array(vol_total_px[c])
        sf  = np.array(vol_slice_frac[c])
        vol_cov    = has.mean()        # fraction of volumes with any scribble
        avg_px     = px.mean()
        avg_sf     = sf.mean()
        name       = CLASS_NAMES.get(c, f'class_{c}')

        if vol_cov == 0.0:
            color = RED;    warn = ' ← NO SCRIBBLE'
        elif vol_cov < 0.8:
            color = YELLOW; warn = f' ← LOW ({vol_cov*100:.0f}%)'
        else:
            color = GREEN;  warn = ''

        print(f"{color}{c:>3}  {name:<22} {vol_cov*100:>7.1f}%  {avg_px:>11.0f}  {avg_sf*100:>12.1f}%{warn}{RESET}")

    # --- Small organ detail ---
    print(f"\n{BOLD}=== Small Organ Detail ==={RESET}")
    for c, organ_name in SMALL_ORGANS.items():
        has  = np.array(vol_has_class[c])
        px   = np.array(vol_total_px[c])
        sf   = np.array(vol_slice_frac[c])
        vol_cov   = has.mean()
        mean_px   = px[px > 0].mean() if (px > 0).any() else 0.0
        avg_sf    = sf.mean()

        color = GREEN if vol_cov >= 0.8 else (YELLOW if vol_cov >= 0.5 else RED)
        print(f"  {color}{organ_name} (class {c}){RESET}")
        print(f"    Volume coverage:        {vol_cov*100:.1f}% ({has.sum()}/{actual_n} volumes)")
        print(f"    Avg scribble px/vol:    {mean_px:.0f}")
        print(f"    Avg slices w/ scribble: {avg_sf*100:.1f}% of slices per volume")
        if vol_cov < 0.8:
            print(f"    {YELLOW}→ Consider centroid 3×3 fallback in scribble_gen.py{RESET}")

    # --- Summary & decision gate ---
    zero_classes = [c for c in range(1, NUM_CLASSES) if not any(vol_has_class[c])]
    low_classes  = [c for c in range(1, NUM_CLASSES)
                    if np.array(vol_has_class[c]).mean() < 0.8 and c not in zero_classes]

    print(f"\n{BOLD}=== Summary ==={RESET}")
    if zero_classes:
        names = [CLASS_NAMES.get(c, str(c)) for c in zero_classes]
        print(f"  {RED}Classes with ZERO scribble across all {actual_n} volumes: {zero_classes} {names}{RESET}")
        print(f"  {RED}→ CRITICAL: these classes cannot be learned at all!{RESET}")
    if low_classes:
        names = [CLASS_NAMES.get(c, str(c)) for c in low_classes]
        print(f"  {YELLOW}Classes with <80% volume coverage: {low_classes} {names}{RESET}")
    if not zero_classes and not low_classes:
        print(f"  {GREEN}All classes ≥80% volume coverage. Scribbles look healthy.{RESET}")

    print(f"\n{BOLD}=== Diagnosis Gate ==={RESET}")
    critical = [c for c in SMALL_ORGANS if not any(vol_has_class[c])]
    low_small = [c for c in SMALL_ORGANS
                 if any(vol_has_class[c]) and np.array(vol_has_class[c]).mean() < 0.8]

    if critical:
        names = [SMALL_ORGANS[c] for c in critical]
        print(f"  {RED}Small organs with ZERO scribbles: {names}{RESET}")
        print(f"  → ACTION REQUIRED: add centroid fallback in data/scribble_gen.py")
    elif low_small:
        names = [SMALL_ORGANS[c] for c in low_small]
        print(f"  {YELLOW}Small organs with <80% volume coverage: {names}{RESET}")
        print(f"  → OPTIONAL: centroid fallback would help these classes")
    else:
        print(f"  {GREEN}Small organ scribbles OK. If epoch5 Dice < 0.45, issue is in model/training.{RESET}")


if __name__ == '__main__':
    main()

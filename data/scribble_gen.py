"""
Scribble annotation generation from full segmentation masks.

Generates thin scribble lines by morphological erosion + skeletonization,
simulating quick physician annotations for weak supervision.
"""

import numpy as np
from skimage.morphology import skeletonize, disk
from scipy.ndimage import binary_erosion, binary_dilation


def generate_scribble(
    mask: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
    erosion_range: tuple = (3, 8),
    dilation_iter: int = 1,
) -> np.ndarray:
    """Generate scribble annotation from a full segmentation mask.

    For each class region, erodes the mask to get interior pixels,
    then extracts the morphological skeleton as a thin scribble line.

    Args:
        mask: Full segmentation mask [H, W] with integer class labels.
        num_classes: Total number of classes (including background).
        ignore_index: Label for unlabeled pixels (default 255).
        erosion_range: (min, max) radius for random erosion disk.
        dilation_iter: Number of dilation iterations to thicken scribble.

    Returns:
        Scribble annotation [H, W], same shape as mask.
        Labeled pixels have class indices; unlabeled pixels have ignore_index.
    """
    assert mask.ndim == 2, f"Expected 2D mask, got shape {mask.shape}"
    scribble = np.full_like(mask, fill_value=ignore_index, dtype=np.uint8)

    for c in range(num_classes):
        region = (mask == c)
        if region.sum() == 0:
            continue

        radius = np.random.randint(erosion_range[0], erosion_range[1] + 1)
        struct = disk(radius)
        eroded = binary_erosion(region, structure=struct)

        if eroded.sum() == 0:
            eroded = region

        skeleton = skeletonize(eroded > 0)

        if dilation_iter > 0:
            skeleton = binary_dilation(skeleton, iterations=dilation_iter)

        scribble[skeleton > 0] = c

    return scribble


def generate_scribble_volume(
    volume_mask: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
    skip_empty: bool = True,
) -> np.ndarray:
    """Generate scribble annotations for a 3D volume.

    Args:
        volume_mask: Full segmentation mask [D, H, W].
        num_classes: Total number of classes.
        ignore_index: Label for unlabeled pixels.
        skip_empty: If True, skip slices where all pixels are background.

    Returns:
        Scribble volume [D, H, W].
    """
    assert volume_mask.ndim == 3, f"Expected 3D volume, got shape {volume_mask.shape}"
    D = volume_mask.shape[0]
    scribble_vol = np.full_like(volume_mask, fill_value=ignore_index, dtype=np.uint8)

    for d in range(D):
        slice_mask = volume_mask[d]
        if skip_empty and np.unique(slice_mask).size <= 1:
            continue
        scribble_vol[d] = generate_scribble(slice_mask, num_classes, ignore_index)

    return scribble_vol


def main():
    """CLI: batch-generate scribble annotations from NIfTI label volumes."""
    import argparse
    import os
    import glob
    import nibabel as nib
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description='Generate scribble annotations from full segmentation labels')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing label .nii.gz files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for scribble .nii.gz files')
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Total number of classes (including background)')
    parser.add_argument('--ignore_index', type=int, default=255)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    label_files = sorted(
        glob.glob(os.path.join(args.input_dir, '*.nii.gz'))
        + glob.glob(os.path.join(args.input_dir, '*.nii'))
    )
    if not label_files:
        print(f"No .nii.gz files found in {args.input_dir}")
        return

    print(f"Found {len(label_files)} label volumes")
    total_labeled = 0
    total_pixels = 0

    for path in tqdm(label_files, desc='Generating scribbles'):
        nii = nib.load(path)
        label_vol = nii.get_fdata().astype(np.uint8)

        if label_vol.ndim == 3:
            label_vol_axial = np.transpose(label_vol, (2, 0, 1))
        else:
            label_vol_axial = label_vol[np.newaxis]

        scribble_vol = generate_scribble_volume(
            label_vol_axial, args.num_classes, args.ignore_index
        )

        if label_vol.ndim == 3:
            scribble_out = np.transpose(scribble_vol, (1, 2, 0))
        else:
            scribble_out = scribble_vol[0]

        out_nii = nib.Nifti1Image(scribble_out.astype(np.uint8), nii.affine, nii.header)
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        nib.save(out_nii, out_path)

        labeled = (scribble_vol != args.ignore_index).sum()
        total_labeled += labeled
        total_pixels += scribble_vol.size

    coverage = total_labeled / max(total_pixels, 1) * 100
    print(f"\nDone! {len(label_files)} volumes processed")
    print(f"Average scribble coverage: {coverage:.2f}%")
    print(f"Output saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

"""Preprocess WORD NIfTI volumes into per-volume h5 files.

Center-crops to target_size, z-score normalizes, pairs with scribble annotations.

Usage:
    python scripts/preprocess_word.py --data_root ./data/WORD --target_size 256
"""
import os
import argparse
import glob
import gc
import numpy as np
import h5py
import nibabel as nib
from tqdm import tqdm


def center_crop_3d(vol, ts):
    _, h, w = vol.shape
    y0 = max(0, (h - ts) // 2)
    x0 = max(0, (w - ts) // 2)
    return vol[:, y0:y0 + ts, x0:x0 + ts]


def process_split(data_root, split, target_size, output_dir):
    split_map = {
        'train': ('imagesTr', 'labelsTr', 'scribblesTr'),
        'val': ('imagesVal', 'labelsVal', None),
    }
    if split not in split_map:
        return
    img_d, lbl_d, scr_d = split_map[split]
    img_dir = os.path.join(data_root, img_d)
    lbl_dir = os.path.join(data_root, lbl_d) if lbl_d else None
    scr_dir = os.path.join(data_root, scr_d) if scr_d else None
    if not os.path.isdir(img_dir):
        print('[%s] SKIP - %s not found' % (split, img_dir))
        return

    out_dir = os.path.join(output_dir, split)
    os.makedirs(out_dir, exist_ok=True)
    img_files = sorted(glob.glob(os.path.join(img_dir, '*.nii.gz')))
    print('[%s] %d volumes -> %s' % (split, len(img_files), out_dir))

    total = 0
    for img_path in tqdm(img_files, desc=split):
        fname = os.path.basename(img_path)
        base = fname.replace('.nii.gz', '')

        image = nib.load(img_path).get_fdata().astype(np.float32)
        if image.ndim == 3:
            image = np.transpose(image, (2, 0, 1))

        if lbl_dir:
            lp = os.path.join(lbl_dir, fname)
            label = nib.load(lp).get_fdata().astype(np.uint8)
            if label.ndim == 3:
                label = np.transpose(label, (2, 0, 1))
        else:
            label = np.zeros(image.shape, dtype=np.uint8)

        if scr_dir and os.path.exists(os.path.join(scr_dir, fname)):
            sp = os.path.join(scr_dir, fname)
            scribble = nib.load(sp).get_fdata().astype(np.uint8)
            if scribble.ndim == 3:
                scribble = np.transpose(scribble, (2, 0, 1))
        else:
            scribble = np.full(image.shape, 255, dtype=np.uint8)

        image = center_crop_3d(image, target_size)
        label = center_crop_3d(label, target_size)
        scribble = center_crop_3d(scribble, target_size)

        mu = image.mean()
        sigma = image.std() + 1e-8
        image = (image - mu) / sigma

        out_path = os.path.join(out_dir, base + '.h5')
        with h5py.File(out_path, 'w') as f:
            f.create_dataset('image', data=image,
                             compression='gzip', compression_opts=4)
            f.create_dataset('label', data=label,
                             compression='gzip', compression_opts=4)
            f.create_dataset('scribble', data=scribble,
                             compression='gzip', compression_opts=4)

        total += image.shape[0]
        del image, label, scribble
        gc.collect()

    print('[%s] Done: %d slices' % (split, total))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Preprocess WORD NIfTI -> h5')
    p.add_argument('--data_root', default='./data/WORD')
    p.add_argument('--target_size', type=int, default=256)
    p.add_argument('--output_dir', default=None)
    a = p.parse_args()
    if a.output_dir is None:
        a.output_dir = os.path.join(a.data_root, 'processed_h5')
    print('Source: %s' % a.data_root)
    print('Output: %s' % a.output_dir)
    print('Size: %dx%d' % (a.target_size, a.target_size))
    for s in ['train', 'val']:
        process_split(a.data_root, s, a.target_size, a.output_dir)
    print('All done!')

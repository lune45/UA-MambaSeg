"""
Dataset classes for WORD and ACDC medical image segmentation.

WORD: Abdominal CT, 150 volumes, 16 organs (loaded from NIfTI/h5).
ACDC: Cardiac MRI, 100 patients, 3 structures + background.

Each dataset returns 2D slices with paired (image, full_label, scribble_label).
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import h5py

import yaml

from .scribble_gen import generate_scribble
from .augmentation import Compose, get_train_transforms, get_val_transforms


class WORDDataset(Dataset):
    """WORD dataset: Whole-organ and ORgan tumor Dataset.

    Loads 2D axial slices from 3D CT volumes. Full labels are used for
    evaluation; scribble labels are used for training.

    Directory layout expected:
        data_root/
            imagesTr/   *.nii.gz
            labelsTr/   *.nii.gz
        or
            train_vol_h5/  *.h5 (keys: 'image', 'label')

    Args:
        data_root: Path to dataset root.
        split: 'train', 'val', or 'test'.
        num_classes: Number of segmentation classes.
        transform: Augmentation pipeline (Compose).
        ignore_index: Label for unlabeled pixels in scribble.
        generate_scribble_online: If True, generate scribble on the fly.
        scribble_dir: Path to pre-generated scribble labels (optional).
        train_ratio: Fraction of volumes for training.
        val_ratio: Fraction of volumes for validation.
    """

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        num_classes: int = 17,
        transform: Compose = None,
        ignore_index: int = 255,
        generate_scribble_online: bool = True,
        scribble_dir: str = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.num_classes = num_classes
        self.transform = transform
        self.ignore_index = ignore_index
        self.generate_scribble_online = generate_scribble_online
        self.scribble_dir = scribble_dir

        self.slices = []
        self._load_data(train_ratio, val_ratio)

    def _load_data(self, train_ratio: float, val_ratio: float):
        """Discover and split volumes, then extract 2D slices."""
        h5_dir = os.path.join(self.data_root, 'train_vol_h5')
        nii_img_dir = os.path.join(self.data_root, 'imagesTr')

        if os.path.isdir(h5_dir):
            vol_files = sorted(glob.glob(os.path.join(h5_dir, '*.h5')))
            self._load_from_h5(vol_files, train_ratio, val_ratio)
        elif os.path.isdir(nii_img_dir):
            img_files = sorted(glob.glob(os.path.join(nii_img_dir, '*.nii.gz')))
            self._load_from_nifti(img_files, train_ratio, val_ratio)
        else:
            raise FileNotFoundError(
                f"No data found in {self.data_root}. "
                f"Expected 'train_vol_h5/' or 'imagesTr/' directory."
            )

    def _split_indices(self, n: int, train_ratio: float, val_ratio: float):
        np.random.seed(42)
        indices = np.random.permutation(n)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        if self.split == 'train':
            return indices[:n_train]
        elif self.split == 'val':
            return indices[n_train:n_train + n_val]
        else:
            return indices[n_train + n_val:]

    def _load_from_h5(self, vol_files, train_ratio, val_ratio):
        split_idx = self._split_indices(len(vol_files), train_ratio, val_ratio)
        for idx in split_idx:
            path = vol_files[idx]
            with h5py.File(path, 'r') as f:
                image = f['image'][:]   # [D, H, W]
                label = f['label'][:]
            scribble_vol = self._load_or_gen_scribble(path, label)
            for d in range(image.shape[0]):
                self.slices.append({
                    'image': image[d].astype(np.float32),
                    'label': label[d].astype(np.uint8),
                    'scribble': scribble_vol[d].astype(np.uint8),
                })

    def _load_from_nifti(self, img_files, train_ratio, val_ratio):
        split_idx = self._split_indices(len(img_files), train_ratio, val_ratio)
        lbl_dir = os.path.join(self.data_root, 'labelsTr')

        for idx in split_idx:
            img_path = img_files[idx]
            fname = os.path.basename(img_path)
            lbl_path = os.path.join(lbl_dir, fname)

            image = nib.load(img_path).get_fdata().astype(np.float32)
            label = nib.load(lbl_path).get_fdata().astype(np.uint8)

            if image.ndim == 3:
                image = np.transpose(image, (2, 0, 1))  # -> [D, H, W]
                label = np.transpose(label, (2, 0, 1))

            scribble_vol = self._load_or_gen_scribble(img_path, label)
            for d in range(image.shape[0]):
                self.slices.append({
                    'image': image[d],
                    'label': label[d],
                    'scribble': scribble_vol[d],
                })

    def _load_or_gen_scribble(self, vol_path, label_vol):
        """Load pre-generated scribble or generate on-the-fly."""
        if self.scribble_dir is not None:
            base = os.path.splitext(os.path.basename(vol_path))[0]
            base = base.replace('.nii', '')
            scrib_path = os.path.join(self.scribble_dir, base + '_scribble.npy')
            if os.path.exists(scrib_path):
                return np.load(scrib_path)

        if self.generate_scribble_online:
            D = label_vol.shape[0]
            scribble_vol = np.full_like(label_vol, self.ignore_index, dtype=np.uint8)
            for d in range(D):
                sl = label_vol[d]
                if np.unique(sl).size > 1:
                    scribble_vol[d] = generate_scribble(
                        sl, self.num_classes, self.ignore_index
                    )
            return scribble_vol

        return np.full_like(label_vol, self.ignore_index, dtype=np.uint8)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        data = self.slices[idx]
        image = data['image'].copy()
        label = data['label'].copy()
        scribble = data['scribble'].copy()

        if self.transform is not None:
            image, label, scribble = self.transform(image, label, scribble)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)  # [1, H, W]
        label = torch.from_numpy(label.astype(np.int64))                 # [H, W]
        scribble = torch.from_numpy(scribble.astype(np.int64))           # [H, W]

        return {
            'image': image,
            'label': label,
            'scribble': scribble,
        }


class ACDCDataset(Dataset):
    """ACDC dataset: Automated Cardiac Diagnosis Challenge.

    Cardiac MRI with 3 structures: LV, RV, MYO (+ background = 4 classes).
    Supports official scribble annotations if available.

    Directory layout expected:
        data_root/
            train/  patient???_frame??.h5 or .nii.gz
            val/
            test/
        or flat h5 structure with split file.

    Args:
        data_root: Path to dataset root.
        split: 'train', 'val', or 'test'.
        num_classes: Number of classes (4 for ACDC).
        transform: Augmentation pipeline.
        ignore_index: Label for unlabeled pixels.
        scribble_dir: Optional path to scribble annotations.
    """

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        num_classes: int = 4,
        transform: Compose = None,
        ignore_index: int = 255,
        scribble_dir: str = None,
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.num_classes = num_classes
        self.transform = transform
        self.ignore_index = ignore_index
        self.scribble_dir = scribble_dir

        self.slices = []
        self._load_data()

    def _load_data(self):
        split_dir = os.path.join(self.data_root, self.split)

        if os.path.isdir(split_dir):
            h5_files = sorted(glob.glob(os.path.join(split_dir, '*.h5')))
            nii_files = sorted(glob.glob(os.path.join(split_dir, '*.nii.gz')))

            if h5_files:
                self._load_h5_files(h5_files)
            elif nii_files:
                self._load_nii_files(nii_files)
            else:
                raise FileNotFoundError(f"No data in {split_dir}")
        else:
            h5_files = sorted(glob.glob(os.path.join(self.data_root, '**', '*.h5'),
                                        recursive=True))
            if h5_files:
                self._load_h5_files_flat(h5_files)
            else:
                raise FileNotFoundError(f"No data found in {self.data_root}")

    def _load_h5_files(self, files):
        for path in files:
            with h5py.File(path, 'r') as f:
                image = f['image'][:]
                label = f['label'][:]
                scribble = (f['scribble'][:] if 'scribble' in f
                            else self._gen_scribble(label))

            if image.ndim == 2:
                self.slices.append({
                    'image': image.astype(np.float32),
                    'label': label.astype(np.uint8),
                    'scribble': scribble.astype(np.uint8),
                })
            else:
                for d in range(image.shape[0]):
                    self.slices.append({
                        'image': image[d].astype(np.float32),
                        'label': label[d].astype(np.uint8),
                        'scribble': scribble[d].astype(np.uint8),
                    })

    def _load_nii_files(self, files):
        img_files = [f for f in files if 'gt' not in f and 'scribble' not in f]
        for img_path in img_files:
            lbl_path = img_path.replace('.nii.gz', '_gt.nii.gz')
            if not os.path.exists(lbl_path):
                continue

            image = nib.load(img_path).get_fdata().astype(np.float32)
            label = nib.load(lbl_path).get_fdata().astype(np.uint8)

            scrib_path = img_path.replace('.nii.gz', '_scribble.nii.gz')
            if os.path.exists(scrib_path):
                scribble = nib.load(scrib_path).get_fdata().astype(np.uint8)
            else:
                scribble = self._gen_scribble(label)

            if image.ndim == 3:
                for d in range(image.shape[-1]):
                    self.slices.append({
                        'image': image[:, :, d],
                        'label': label[:, :, d],
                        'scribble': scribble[:, :, d] if scribble.ndim == 3
                                    else scribble,
                    })
            else:
                self.slices.append({
                    'image': image,
                    'label': label,
                    'scribble': scribble,
                })

    def _load_h5_files_flat(self, files):
        self._load_h5_files(files)

    def _gen_scribble(self, label):
        if label.ndim == 3:
            scribble = np.full_like(label, self.ignore_index, dtype=np.uint8)
            for d in range(label.shape[0]):
                if np.unique(label[d]).size > 1:
                    scribble[d] = generate_scribble(
                        label[d], self.num_classes, self.ignore_index
                    )
            return scribble
        return generate_scribble(label, self.num_classes, self.ignore_index)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        data = self.slices[idx]
        image = data['image'].copy()
        label = data['label'].copy()
        scribble = data['scribble'].copy()

        if self.transform is not None:
            image, label, scribble = self.transform(image, label, scribble)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.int64))
        scribble = torch.from_numpy(scribble.astype(np.int64))

        return {
            'image': image,
            'label': label,
            'scribble': scribble,
        }


def build_dataset(config_path: str, split: str = 'train'):
    """Factory function to build dataset from config file path.

    Args:
        config_path: Path to YAML config file.
        split: 'train', 'val', or 'test'.

    Returns:
        Dataset instance.
    """
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg['data']
    model_cfg = cfg['model']

    if split == 'train':
        transform = get_train_transforms({
            'input_size': model_cfg.get('input_size', [256, 256]),
            'augmentation': cfg.get('augmentation', {}),
        })
    else:
        transform = get_val_transforms({
            'input_size': model_cfg.get('input_size', [256, 256]),
            'augmentation': cfg.get('augmentation', {}),
        })

    if data_cfg['dataset'] == 'WORD':
        return WORDDataset(
            data_root=data_cfg['data_root'],
            split=split,
            num_classes=model_cfg['num_classes'],
            transform=transform,
            ignore_index=data_cfg.get('ignore_index', 255),
            train_ratio=data_cfg.get('train_split', 0.7),
            val_ratio=data_cfg.get('val_split', 0.1),
        )
    elif data_cfg['dataset'] == 'ACDC':
        return ACDCDataset(
            data_root=data_cfg['data_root'],
            split=split,
            num_classes=model_cfg['num_classes'],
            transform=transform,
            ignore_index=data_cfg.get('ignore_index', 255),
        )
    else:
        raise ValueError(f"Unknown dataset: {data_cfg['dataset']}")

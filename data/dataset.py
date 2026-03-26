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
    """WORD dataset: Whole abdomen ORgan segmentation Dataset.

    Loads 2D axial slices from 3D CT volumes. Full labels are used for
    evaluation; scribble labels (official or generated) are used for training.

    Uses the official WORD directory layout:
        data_root/
            imagesTr/    *.nii.gz  (100 training volumes)
            labelsTr/    *.nii.gz  (100 training labels)
            scribblesTr/ *.nii.gz  (100 official scribble annotations)
            imagesVal/   *.nii.gz  (20 validation volumes)
            labelsVal/   *.nii.gz  (20 validation labels)
            imagesTs/    *.nii.gz  (30 test volumes)

    Args:
        data_root: Path to dataset root.
        split: 'train', 'val', or 'test'.
        num_classes: Number of segmentation classes (17 for WORD).
        transform: Augmentation pipeline (Compose).
        ignore_index: Label for unlabeled pixels in scribble.
        use_official_scribble: If True, load from scribblesTr/ (default).
        crop_size: Target H, W for center-cropping each slice (None = no crop).
    """

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        num_classes: int = 17,
        transform: Compose = None,
        ignore_index: int = 255,
        use_official_scribble: bool = True,
        crop_size: tuple = None,
        **kwargs,
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.num_classes = num_classes
        self.transform = transform
        self.ignore_index = ignore_index
        self.use_official_scribble = use_official_scribble
        self.crop_size = crop_size

        self.slices = []
        self._load_data()

    def _load_data(self):
        """Load volumes using the official WORD train/val/test split."""
        if self.split == 'train':
            img_dir = os.path.join(self.data_root, 'imagesTr')
            lbl_dir = os.path.join(self.data_root, 'labelsTr')
            scr_dir = os.path.join(self.data_root, 'scribblesTr')
        elif self.split == 'val':
            img_dir = os.path.join(self.data_root, 'imagesVal')
            lbl_dir = os.path.join(self.data_root, 'labelsVal')
            scr_dir = None
        else:
            img_dir = os.path.join(self.data_root, 'imagesTs')
            lbl_dir = None
            scr_dir = None

        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        img_files = sorted(glob.glob(os.path.join(img_dir, '*.nii.gz')))
        print(f"[WORDDataset] Loading {self.split}: {len(img_files)} volumes from {img_dir}")

        for img_path in img_files:
            fname = os.path.basename(img_path)
            image = nib.load(img_path).get_fdata().astype(np.float32)

            if lbl_dir is not None:
                lbl_path = os.path.join(lbl_dir, fname)
                if os.path.exists(lbl_path):
                    label = nib.load(lbl_path).get_fdata().astype(np.uint8)
                else:
                    label = np.zeros_like(image, dtype=np.uint8)
            else:
                label = np.zeros_like(image, dtype=np.uint8)

            if image.ndim == 3:
                image = np.transpose(image, (2, 0, 1))  # -> [D, H, W]
                label = np.transpose(label, (2, 0, 1))

            scribble_vol = self._load_scribble(fname, label, scr_dir)

            # Per-volume z-score normalization
            mu, sigma = image.mean(), image.std() + 1e-8
            image = (image - mu) / sigma

            for d in range(image.shape[0]):
                sl_img = image[d]
                sl_lbl = label[d]
                sl_scr = scribble_vol[d]

                if self.crop_size is not None:
                    sl_img, sl_lbl, sl_scr = self._center_crop(
                        sl_img, sl_lbl, sl_scr, self.crop_size)

                self.slices.append({
                    'image': sl_img.astype(np.float32),
                    'label': sl_lbl.astype(np.uint8),
                    'scribble': sl_scr.astype(np.uint8),
                })

        print(f"[WORDDataset] {self.split}: {len(self.slices)} slices loaded")

    def _load_scribble(self, fname, label_vol, scr_dir):
        """Load official scribble or generate on-the-fly."""
        if self.use_official_scribble and scr_dir is not None:
            scr_path = os.path.join(scr_dir, fname)
            if os.path.exists(scr_path):
                scribble = nib.load(scr_path).get_fdata().astype(np.uint8)
                if scribble.ndim == 3:
                    scribble = np.transpose(scribble, (2, 0, 1))
                return scribble

        D = label_vol.shape[0]
        scribble_vol = np.full_like(label_vol, self.ignore_index, dtype=np.uint8)
        for d in range(D):
            sl = label_vol[d]
            if np.unique(sl).size > 1:
                scribble_vol[d] = generate_scribble(
                    sl, self.num_classes, self.ignore_index
                )
        return scribble_vol

    @staticmethod
    def _center_crop(image, label, scribble, crop_size):
        h, w = image.shape[-2:]
        ch, cw = crop_size
        y0 = max(0, (h - ch) // 2)
        x0 = max(0, (w - cw) // 2)
        return (
            image[y0:y0+ch, x0:x0+cw],
            label[y0:y0+ch, x0:x0+cw],
            scribble[y0:y0+ch, x0:x0+cw],
        )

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


class WORDDatasetH5(Dataset):
    """Memory-efficient WORD dataset using pre-processed h5 files.

    Expects data_root/processed_h5/{split}/*.h5 with keys image/label/scribble.
    Slices are loaded lazily from disk to avoid OOM on large datasets.
    Run scripts/preprocess_word.py first to generate the h5 files.
    """

    def __init__(self, data_root, split='train', num_classes=17,
                 transform=None, ignore_index=255, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.transform = transform
        self.ignore_index = ignore_index
        h5_dir = os.path.join(data_root, 'processed_h5', split)
        if not os.path.isdir(h5_dir):
            raise FileNotFoundError(
                "Processed h5 not found: %s. "
                "Run: python scripts/preprocess_word.py" % h5_dir)
        self.index = []
        h5_files = sorted(glob.glob(os.path.join(h5_dir, '*.h5')))
        for hp in h5_files:
            with h5py.File(hp, 'r') as f:
                n = f['image'].shape[0]
            for s in range(n):
                self.index.append((hp, s))
        print("[WORDDatasetH5] %s: %d vols, %d slices (lazy)" %
              (split, len(h5_files), len(self.index)))

        # Oversample slices containing small organs: esophagus(7) 6×, adrenal(12) 4×
        if split == 'train':
            extra_esophagus = []
            extra_adrenal_only = []
            print("[WORDDatasetH5] Scanning for small-organ slices (esophagus=7, adrenal=12)...")
            for hp in h5_files:
                with h5py.File(hp, 'r') as f:
                    if 'scribble' not in f:
                        continue
                    scr_vol = f['scribble'][:]  # [n, H, W]
                for si in range(scr_vol.shape[0]):
                    sl = scr_vol[si]
                    has_eso = (sl == 7).any()
                    has_adr = (sl == 12).any()
                    if has_eso:
                        extra_esophagus.append((hp, si))
                    if has_adr and not has_eso:
                        extra_adrenal_only.append((hp, si))
            # esophagus 6×, adrenal-only 4×
            self.index += extra_esophagus * (6 - 1)
            self.index += extra_adrenal_only * (4 - 1)
            n_eso_total = len(extra_esophagus) * 6
            print("[WORDDatasetH5] Esophagus slices: %d → %d (×6)" %
                  (len(extra_esophagus), n_eso_total))
            print("[WORDDatasetH5] Adrenal-only slices: %d → %d (×4)" %
                  (len(extra_adrenal_only), len(extra_adrenal_only) * 4))
            print("[WORDDatasetH5] Total train samples: %d" % len(self.index))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        hp, si = self.index[idx]
        with h5py.File(hp, 'r') as f:
            img = f['image'][si].astype(np.float32)
            lbl = f['label'][si].astype(np.uint8)
            scr = (f['scribble'][si].astype(np.uint8) if 'scribble' in f
                   else np.full_like(lbl, self.ignore_index))
        if self.transform is not None:
            img, lbl, scr = self.transform(img, lbl, scr)
        return {
            'image': torch.from_numpy(img.astype(np.float32)).unsqueeze(0),
            'label': torch.from_numpy(lbl.astype(np.int64)),
            'scribble': torch.from_numpy(scr.astype(np.int64)),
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
    input_size = model_cfg.get('input_size', [256, 256])

    if split == 'train':
        transform = get_train_transforms({
            'input_size': input_size,
            'augmentation': cfg.get('augmentation', {}),
        })
    else:
        transform = get_val_transforms({
            'input_size': input_size,
            'augmentation': cfg.get('augmentation', {}),
        })

    if data_cfg['dataset'] == 'WORD':
        dr = data_cfg['data_root']
        h5_dir = os.path.join(dr, 'processed_h5', split)
        if os.path.isdir(h5_dir):
            return WORDDatasetH5(
                data_root=dr, split=split,
                num_classes=model_cfg['num_classes'],
                transform=transform,
                ignore_index=data_cfg.get('ignore_index', 255),
            )
        return WORDDataset(
            data_root=dr, split=split,
            num_classes=model_cfg['num_classes'],
            transform=transform,
            ignore_index=data_cfg.get('ignore_index', 255),
            use_official_scribble=data_cfg.get('use_official_scribble', True),
            crop_size=tuple(input_size),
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

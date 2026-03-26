"""
Data augmentation transforms for medical image segmentation.

Provides paired transforms that apply identical spatial transforms
to both the image and its corresponding label / scribble map.
"""

import random

import numpy as np
import cv2
from scipy.ndimage import map_coordinates, gaussian_filter


class Compose:
    """Chain multiple transforms sequentially."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, image: np.ndarray, label: np.ndarray, scribble: np.ndarray):
        for t in self.transforms:
            image, label, scribble = t(image, label, scribble)
        return image, label, scribble


class RandomFlip:
    """Random horizontal and vertical flips."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, label, scribble):
        if np.random.rand() < self.p:
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()
            scribble = np.flip(scribble, axis=1).copy()
        if np.random.rand() < self.p:
            image = np.flip(image, axis=0).copy()
            label = np.flip(label, axis=0).copy()
            scribble = np.flip(scribble, axis=0).copy()
        return image, label, scribble


class RandomRotation:
    """Random rotation within a degree range."""

    def __init__(self, angle_range: tuple = (-15, 15), p: float = 0.3):
        self.angle_range = angle_range
        self.p = p

    def __call__(self, image, label, scribble):
        if np.random.rand() >= self.p:
            return image, label, scribble
        angle = np.random.uniform(self.angle_range[0], self.angle_range[1])
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

        image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        label = cv2.warpAffine(label.astype(np.float32), M, (w, h),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REFLECT).astype(label.dtype)
        scribble = cv2.warpAffine(scribble.astype(np.float32), M, (w, h),
                                  flags=cv2.INTER_NEAREST,
                                  borderValue=255).astype(scribble.dtype)
        return image, label, scribble


class RandomScale:
    """Random scale (resize then center-crop or pad back to original size)."""

    def __init__(self, scale_range: tuple = (0.85, 1.15), p: float = 0.3):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, image, label, scribble):
        if np.random.rand() >= self.p:
            return image, label, scribble
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)

        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label.astype(np.float32), (new_w, new_h),
                           interpolation=cv2.INTER_NEAREST).astype(label.dtype)
        scribble = cv2.resize(scribble.astype(np.float32), (new_w, new_h),
                              interpolation=cv2.INTER_NEAREST).astype(scribble.dtype)

        image, label, scribble = self._crop_or_pad(image, label, scribble, h, w)
        return image, label, scribble

    @staticmethod
    def _crop_or_pad(image, label, scribble, target_h, target_w):
        h, w = image.shape[:2]
        if h > target_h:
            y_off = (h - target_h) // 2
            image = image[y_off:y_off + target_h]
            label = label[y_off:y_off + target_h]
            scribble = scribble[y_off:y_off + target_h]
        elif h < target_h:
            pad_top = (target_h - h) // 2
            pad_bot = target_h - h - pad_top
            image = np.pad(image, ((pad_top, pad_bot), (0, 0)), mode='reflect')
            label = np.pad(label, ((pad_top, pad_bot), (0, 0)), mode='reflect')
            scribble = np.pad(scribble, ((pad_top, pad_bot), (0, 0)),
                              mode='constant', constant_values=255)

        h, w = image.shape[:2]
        if w > target_w:
            x_off = (w - target_w) // 2
            image = image[:, x_off:x_off + target_w]
            label = label[:, x_off:x_off + target_w]
            scribble = scribble[:, x_off:x_off + target_w]
        elif w < target_w:
            pad_left = (target_w - w) // 2
            pad_right = target_w - w - pad_left
            image = np.pad(image, ((0, 0), (pad_left, pad_right)), mode='reflect')
            label = np.pad(label, ((0, 0), (pad_left, pad_right)), mode='reflect')
            scribble = np.pad(scribble, ((0, 0), (pad_left, pad_right)),
                              mode='constant', constant_values=255)
        return image, label, scribble


class ElasticDeform:
    """Elastic deformation for medical image augmentation."""

    def __init__(self, alpha: float = 100.0, sigma: float = 10.0, p: float = 0.3):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, image, label, scribble):
        if np.random.rand() > self.p:
            return image, label, scribble

        h, w = image.shape[:2]
        dx = gaussian_filter(np.random.randn(h, w), self.sigma) * self.alpha
        dy = gaussian_filter(np.random.randn(h, w), self.sigma) * self.alpha

        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        coords = [np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]

        image = map_coordinates(image, coords, order=1, mode='reflect').reshape(h, w)
        label = map_coordinates(label, coords, order=0, mode='reflect').reshape(h, w)
        scribble = map_coordinates(scribble, coords, order=0, mode='constant',
                                   cval=255).reshape(h, w)
        return image, label, scribble


class SmallOrganZoomIn:
    """Zoom into small organ regions to increase their effective resolution.

    Uses cv2 for resizing (safe in DataLoader fork workers; torch ops can deadlock).
    """

    def __init__(self, organ_ids=(7,), zoom_prob=0.7, zoom_scale=(1.8, 2.5)):
        self.organ_ids = organ_ids
        self.zoom_prob = zoom_prob
        self.zoom_scale = zoom_scale

    def __call__(self, image, label, scribble):
        has_organ = any((scribble == oid).sum() > 0 for oid in self.organ_ids)
        if not has_organ or random.random() > self.zoom_prob:
            return image, label, scribble

        mask = sum((scribble == oid) for oid in self.organ_ids).astype(bool)
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return image, label, scribble

        r_min, r_max = rows[0], rows[-1]
        c_min, c_max = cols[0], cols[-1]
        H, W = image.shape[-2], image.shape[-1]

        scale = random.uniform(*self.zoom_scale)
        h_center = (r_min + r_max) // 2
        w_center = (c_min + c_max) // 2
        crop_h = max(int(H / scale), r_max - r_min + 20)
        crop_w = max(int(W / scale), c_max - c_min + 20)

        r_start = max(0, h_center - crop_h // 2)
        r_end = min(H, r_start + crop_h)
        c_start = max(0, w_center - crop_w // 2)
        c_end = min(W, c_start + crop_w)

        if image.ndim == 2:
            cropped_img = image[r_start:r_end, c_start:c_end]
            cropped_lbl = label[r_start:r_end, c_start:c_end]
            cropped_scr = scribble[r_start:r_end, c_start:c_end]

            img_r = cv2.resize(cropped_img, (W, H), interpolation=cv2.INTER_LINEAR)
            lbl_r = cv2.resize(cropped_lbl.astype(np.float32), (W, H),
                               interpolation=cv2.INTER_NEAREST).astype(label.dtype)
            scr_r = cv2.resize(cropped_scr.astype(np.float32), (W, H),
                               interpolation=cv2.INTER_NEAREST).astype(scribble.dtype)
            return img_r, lbl_r, scr_r

        return image, label, scribble


class Normalize:
    """Z-score normalization using per-slice or provided statistics."""

    def __init__(self, mean: float = None, std: float = None):
        self.mean = mean
        self.std = std

    def __call__(self, image, label, scribble):
        image = image.astype(np.float32)
        mean = self.mean if self.mean is not None else image.mean()
        std = self.std if self.std is not None else (image.std() + 1e-8)
        image = (image - mean) / std
        return image, label, scribble


class Resize:
    """Resize image and labels to target size."""

    def __init__(self, target_size: tuple):
        self.target_size = target_size  # (H, W)

    def __call__(self, image, label, scribble):
        h, w = self.target_size
        ih = image.shape[-2] if image.ndim >= 2 else image.shape[0]
        iw = image.shape[-1]
        if ih == h and iw == w:
            return image, label, scribble  # H5 already 256×256 → skip redundant resize
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label.astype(np.float32), (w, h),
                           interpolation=cv2.INTER_NEAREST).astype(label.dtype)
        scribble = cv2.resize(scribble.astype(np.float32), (w, h),
                              interpolation=cv2.INTER_NEAREST).astype(scribble.dtype)
        return image, label, scribble


def get_train_transforms(cfg: dict) -> Compose:
    """Build training augmentation pipeline from config.

    Args:
        cfg: Augmentation config dict with keys like random_flip, random_rotation, etc.

    Returns:
        Compose transform pipeline.
    """
    transforms = []
    input_size = cfg.get('input_size', [256, 256])
    transforms.append(Resize(tuple(input_size)))

    aug_cfg = cfg.get('augmentation', cfg)

    transforms.append(SmallOrganZoomIn(organ_ids=[7, 12], zoom_prob=0.7, zoom_scale=(1.8, 2.5)))

    if aug_cfg.get('random_flip', True):
        transforms.append(RandomFlip(p=0.5))
    if aug_cfg.get('random_rotation'):
        rot_p = aug_cfg.get('rotation_prob', 0.3)
        transforms.append(RandomRotation(tuple(aug_cfg['random_rotation']), p=rot_p))
    if aug_cfg.get('random_scale'):
        scale_p = aug_cfg.get('scale_prob', 0.3)
        transforms.append(RandomScale(tuple(aug_cfg['random_scale']), p=scale_p))
    if aug_cfg.get('elastic_deform', False):
        elastic_p = aug_cfg.get('elastic_prob', 0.3)
        transforms.append(ElasticDeform(p=elastic_p))
    # Online per-slice Normalize removed: H5 already has volume-level Z-score (mean≈0, std≈1).
    # Double normalization distorts contrast; single volume-level Z-score is sufficient.

    return Compose(transforms)


def get_val_transforms(cfg: dict) -> Compose:
    """Build validation/test transform pipeline (resize only; H5 already Z-score normalized).

    Args:
        cfg: Config dict.

    Returns:
        Compose transform pipeline.
    """
    transforms = []
    input_size = cfg.get('input_size', [256, 256])
    transforms.append(Resize(tuple(input_size)))
    # No online Normalize: H5 preprocessed with volume-level Z-score.

    return Compose(transforms)

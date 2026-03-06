"""
Data augmentation transforms for medical image segmentation.

Provides paired transforms that apply identical spatial transforms
to both the image and its corresponding label / scribble map.
"""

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

    def __init__(self, angle_range: tuple = (-15, 15)):
        self.angle_range = angle_range

    def __call__(self, image, label, scribble):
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

    def __init__(self, scale_range: tuple = (0.8, 1.2)):
        self.scale_range = scale_range

    def __call__(self, image, label, scribble):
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
    if aug_cfg.get('random_flip', True):
        transforms.append(RandomFlip(p=0.5))
    if aug_cfg.get('random_rotation'):
        transforms.append(RandomRotation(tuple(aug_cfg['random_rotation'])))
    if aug_cfg.get('random_scale'):
        transforms.append(RandomScale(tuple(aug_cfg['random_scale'])))
    if aug_cfg.get('elastic_deform', False):
        transforms.append(ElasticDeform())
    if aug_cfg.get('normalize', True):
        transforms.append(Normalize())

    return Compose(transforms)


def get_val_transforms(cfg: dict) -> Compose:
    """Build validation/test transform pipeline (resize + normalize only).

    Args:
        cfg: Config dict.

    Returns:
        Compose transform pipeline.
    """
    transforms = []
    input_size = cfg.get('input_size', [256, 256])
    transforms.append(Resize(tuple(input_size)))

    aug_cfg = cfg.get('augmentation', cfg)
    if aug_cfg.get('normalize', True):
        transforms.append(Normalize())

    return Compose(transforms)

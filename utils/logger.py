"""
TensorBoard logging utility for training monitoring.

Logs scalar metrics (loss, Dice), images (segmentation overlays),
and learning rate schedules.
"""

import os
from torch.utils.tensorboard import SummaryWriter
import numpy as np


class TBLogger:
    """TensorBoard logger with convenience methods for segmentation tasks.

    Args:
        log_dir: Directory to save TensorBoard event files.
    """

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a single scalar value."""
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Log multiple scalars under a group."""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_loss(self, loss_dict: dict, step: int, prefix: str = 'train'):
        """Log all components of the loss function.

        Args:
            loss_dict: Dictionary like {'L_sup': 0.5, 'L_pseudo': 0.3, ...}.
            step: Global training step.
            prefix: 'train' or 'val'.
        """
        for name, value in loss_dict.items():
            self.writer.add_scalar(f'{prefix}/{name}', value, step)

    def log_metrics(self, metrics: dict, step: int, prefix: str = 'val'):
        """Log evaluation metrics.

        Args:
            metrics: Dictionary with 'mean_dice', 'mean_hd95', etc.
            step: Global training step or epoch.
            prefix: 'val' or 'test'.
        """
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and not np.isnan(value) and not np.isinf(value):
                self.writer.add_scalar(f'{prefix}/{name}', value, step)

    def log_image(self, tag: str, image: np.ndarray, step: int):
        """Log an image (HWC uint8 or HW float).

        Args:
            tag: Image tag name.
            image: Image array. HWC for color, HW for grayscale.
            step: Global step.
        """
        if image.ndim == 2:
            self.writer.add_image(tag, image, step, dataformats='HW')
        else:
            self.writer.add_image(tag, image, step, dataformats='HWC')

    def log_lr(self, lr: float, step: int):
        """Log current learning rate."""
        self.writer.add_scalar('train/lr', lr, step)

    def close(self):
        self.writer.close()

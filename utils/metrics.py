"""
Evaluation metrics for medical image segmentation.

Implements Dice Similarity Coefficient (DSC), Hausdorff Distance 95 (HD95),
Average Surface Distance (ASD), and Normalized Surface Distance (NSD)
for per-class and mean evaluation.
"""

import numpy as np
from medpy.metric.binary import hd95 as medpy_hd95
from medpy.metric.binary import asd as medpy_asd
import surface_distance


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Dice Similarity Coefficient for binary masks.

    Args:
        pred: Binary prediction mask.
        target: Binary ground truth mask.

    Returns:
        Dice score in [0, 1].
    """
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return 1.0
    if pred.sum() == 0 or target.sum() == 0:
        return 0.0

    intersection = (pred & target).sum()
    return float(2.0 * intersection / (pred.sum() + target.sum()))


def compute_hd95(pred: np.ndarray, target: np.ndarray, voxel_spacing=None) -> float:
    """Compute 95th percentile Hausdorff Distance.

    Args:
        pred: Binary prediction mask.
        target: Binary ground truth mask.
        voxel_spacing: Pixel/voxel spacing for physical distance.

    Returns:
        HD95 in physical units, or np.inf if either mask is empty.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 or target.sum() == 0:
        return np.inf

    kwargs = {}
    if voxel_spacing is not None:
        kwargs['voxelspacing'] = voxel_spacing
    return float(medpy_hd95(pred, target, **kwargs))


def compute_asd(pred: np.ndarray, target: np.ndarray, voxel_spacing=None) -> float:
    """Compute Average Surface Distance.

    Args:
        pred: Binary prediction mask.
        target: Binary ground truth mask.
        voxel_spacing: Pixel/voxel spacing for physical distance.

    Returns:
        ASD in physical units, or np.inf if either mask is empty.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 or target.sum() == 0:
        return np.inf

    kwargs = {}
    if voxel_spacing is not None:
        kwargs['voxelspacing'] = voxel_spacing
    return float(medpy_asd(pred, target, **kwargs))


def compute_nsd(pred: np.ndarray, target: np.ndarray,
                spacing_mm=None, tolerance_mm: float = 2.0) -> float:
    """Compute Normalized Surface Distance (NSD).

    Args:
        pred: Binary prediction mask.
        target: Binary ground truth mask.
        spacing_mm: Voxel spacing in mm. Defaults to (1, 1) for 2D.
        tolerance_mm: Distance tolerance in mm.

    Returns:
        NSD in [0, 1], or 0.0 if either mask is empty.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 or target.sum() == 0:
        return 0.0

    if spacing_mm is None:
        spacing_mm = (1.0,) * pred.ndim

    sd = surface_distance.compute_surface_distances(target, pred, spacing_mm)
    nsd = surface_distance.compute_surface_overlap_at_tolerance(sd, tolerance_mm)
    return float(np.mean(nsd))


def evaluate_volume(
    pred_vol: np.ndarray,
    target_vol: np.ndarray,
    num_classes: int,
    voxel_spacing=None,
    class_names: list = None,
) -> dict:
    """Evaluate segmentation quality for a 3D volume (or 2D image).

    Computes per-class Dice, HD95, and ASD, plus their mean values
    (excluding background class 0).

    Args:
        pred_vol: Predicted segmentation [D, H, W] or [H, W].
        target_vol: Ground truth segmentation, same shape.
        num_classes: Total number of classes including background.
        voxel_spacing: Optional voxel spacing tuple.
        class_names: Optional list of class names for reporting.

    Returns:
        Dictionary with per-class and mean metrics:
        {
            'dice_per_class': {cls_name: score, ...},
            'hd95_per_class': {...},
            'asd_per_class': {...},
            'mean_dice': float,
            'mean_hd95': float,
            'mean_asd': float,
        }
    """
    assert pred_vol.shape == target_vol.shape, (
        f"Shape mismatch: pred {pred_vol.shape} vs target {target_vol.shape}"
    )

    if class_names is None:
        class_names = [f'class_{i}' for i in range(num_classes)]

    dice_scores = {}
    hd95_scores = {}
    asd_scores = {}

    for c in range(1, num_classes):  # skip background
        pred_c = (pred_vol == c)
        target_c = (target_vol == c)

        name = class_names[c] if c < len(class_names) else f'class_{c}'
        dice_scores[name] = compute_dice(pred_c, target_c)

        if target_c.sum() > 0:
            hd95_scores[name] = compute_hd95(pred_c, target_c, voxel_spacing)
            asd_scores[name] = compute_asd(pred_c, target_c, voxel_spacing)
        else:
            hd95_scores[name] = np.nan
            asd_scores[name] = np.nan

    valid_dice = [v for v in dice_scores.values() if not np.isnan(v)]
    valid_hd95 = [v for v in hd95_scores.values()
                  if not np.isnan(v) and not np.isinf(v)]
    valid_asd = [v for v in asd_scores.values()
                 if not np.isnan(v) and not np.isinf(v)]

    return {
        'dice_per_class': dice_scores,
        'hd95_per_class': hd95_scores,
        'asd_per_class': asd_scores,
        'mean_dice': float(np.mean(valid_dice)) if valid_dice else 0.0,
        'mean_hd95': float(np.mean(valid_hd95)) if valid_hd95 else np.inf,
        'mean_asd': float(np.mean(valid_asd)) if valid_asd else np.inf,
    }


def count_parameters(model) -> float:
    """Count trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def compute_flops(model, input_size=(1, 1, 256, 256), device='cuda') -> float:
    """Estimate FLOPs in GFLOPs using thop. Returns 0 if thop unavailable."""
    import torch
    try:
        from thop import profile
    except ImportError:
        return 0.0
    model.eval()
    model = model.to(device)
    x = torch.randn(*input_size, device=device)
    with torch.no_grad():
        flops, _ = profile(model, inputs=(x,), verbose=False)
    return flops / 1e9


def measure_fps(model, input_size=(1, 1, 256, 256), device='cuda',
                warmup: int = 50, runs: int = 200) -> float:
    """Measure inference speed in frames per second.

    Args:
        model: PyTorch model.
        input_size: Input tensor shape (B, C, H, W).
        device: Device for inference.
        warmup: Number of warmup iterations.
        runs: Number of timed iterations.

    Returns:
        FPS (frames per second).
    """
    import torch
    import time

    model.eval()
    model = model.to(device)
    x = torch.randn(*input_size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(runs):
            _ = model(x)
        torch.cuda.synchronize()
        elapsed = time.time() - start

    return runs / elapsed

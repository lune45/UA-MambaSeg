"""
Visualization utilities for medical image segmentation results.

Generates overlay images showing predictions vs ground truth,
uncertainty maps, and scribble annotations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


ORGAN_COLORS_17 = [
    [0, 0, 0],        # 0: background
    [255, 0, 0],      # 1: liver
    [0, 255, 0],      # 2: spleen
    [0, 0, 255],      # 3: left kidney
    [255, 255, 0],    # 4: right kidney
    [255, 0, 255],    # 5: stomach
    [0, 255, 255],    # 6: gallbladder
    [128, 0, 0],      # 7: esophagus
    [0, 128, 0],      # 8: pancreas
    [0, 0, 128],      # 9: duodenum
    [128, 128, 0],    # 10: colon
    [128, 0, 128],    # 11: intestine
    [0, 128, 128],    # 12: adrenal
    [255, 128, 0],    # 13: rectum
    [128, 255, 0],    # 14: bladder
    [255, 0, 128],    # 15: head of femur L
    [0, 128, 255],    # 16: head of femur R
]

ACDC_COLORS_4 = [
    [0, 0, 0],        # 0: background
    [255, 0, 0],      # 1: RV
    [0, 255, 0],      # 2: MYO
    [0, 0, 255],      # 3: LV
]


def label_to_color(label: np.ndarray, num_classes: int = 17) -> np.ndarray:
    """Convert integer label map to RGB color image.

    Args:
        label: Integer label map [H, W] with values in [0, num_classes).
        num_classes: Number of classes.

    Returns:
        RGB image [H, W, 3] in uint8.
    """
    if num_classes <= 4:
        palette = np.array(ACDC_COLORS_4, dtype=np.uint8)
    else:
        palette = np.array(ORGAN_COLORS_17, dtype=np.uint8)

    if len(palette) < num_classes:
        extra = np.random.RandomState(42).randint(0, 256, (num_classes - len(palette), 3))
        palette = np.concatenate([palette, extra.astype(np.uint8)], axis=0)

    color = palette[label.clip(0, len(palette) - 1)]
    return color


def visualize_segmentation(
    image: np.ndarray,
    gt_label: np.ndarray,
    pred_label: np.ndarray,
    scribble: np.ndarray = None,
    uncertainty: np.ndarray = None,
    num_classes: int = 17,
    alpha: float = 0.5,
    save_path: str = None,
) -> np.ndarray:
    """Create a comparison visualization of segmentation results.

    Generates a multi-panel figure:
      [Input | GT | Prediction | Scribble (opt) | Uncertainty (opt)]

    Args:
        image: Input image [H, W], normalized float.
        gt_label: Ground truth label [H, W].
        pred_label: Predicted label [H, W].
        scribble: Optional scribble annotation [H, W].
        uncertainty: Optional uncertainty map [H, W] in [0, 1].
        num_classes: Number of classes.
        alpha: Overlay transparency.
        save_path: If provided, save figure to this path.

    Returns:
        Figure as RGB numpy array [H_fig, W_fig, 3].
    """
    n_panels = 3
    if scribble is not None:
        n_panels += 1
    if uncertainty is not None:
        n_panels += 1

    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4))
    if n_panels == 1:
        axes = [axes]

    img_display = _normalize_for_display(image)

    axes[0].imshow(img_display, cmap='gray')
    axes[0].set_title('Input')
    axes[0].axis('off')

    gt_color = label_to_color(gt_label, num_classes)
    overlay_gt = _overlay(img_display, gt_color, alpha)
    axes[1].imshow(overlay_gt)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    pred_color = label_to_color(pred_label, num_classes)
    overlay_pred = _overlay(img_display, pred_color, alpha)
    axes[2].imshow(overlay_pred)
    axes[2].set_title('Prediction')
    axes[2].axis('off')

    panel_idx = 3
    if scribble is not None:
        scrib_vis = _visualize_scribble(img_display, scribble, num_classes)
        axes[panel_idx].imshow(scrib_vis)
        axes[panel_idx].set_title('Scribble')
        axes[panel_idx].axis('off')
        panel_idx += 1

    if uncertainty is not None:
        axes[panel_idx].imshow(img_display, cmap='gray')
        im = axes[panel_idx].imshow(uncertainty, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        axes[panel_idx].set_title('Uncertainty')
        axes[panel_idx].axis('off')
        plt.colorbar(im, ax=axes[panel_idx], fraction=0.046)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    # matplotlib>=3.8 may not provide tostring_rgb on FigureCanvasAgg
    if hasattr(fig.canvas, "tostring_rgb"):
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    else:
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        buf = rgba[..., :3]
    plt.close(fig)
    return buf


def _normalize_for_display(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32)
    vmin, vmax = np.percentile(img, [1, 99])
    if vmax - vmin < 1e-6:
        return np.zeros_like(img)
    img = np.clip((img - vmin) / (vmax - vmin), 0, 1)
    return (img * 255).astype(np.uint8)


def _overlay(gray: np.ndarray, color: np.ndarray, alpha: float) -> np.ndarray:
    gray_rgb = np.stack([gray] * 3, axis=-1) if gray.ndim == 2 else gray
    mask = (color.sum(axis=-1) > 0)
    result = gray_rgb.copy().astype(np.float32)
    result[mask] = (1 - alpha) * result[mask] + alpha * color[mask].astype(np.float32)
    return result.astype(np.uint8)


def _visualize_scribble(gray: np.ndarray, scribble: np.ndarray,
                        num_classes: int) -> np.ndarray:
    gray_rgb = np.stack([gray] * 3, axis=-1) if gray.ndim == 2 else gray
    result = gray_rgb.copy().astype(np.float32)

    if num_classes <= 4:
        palette = np.array(ACDC_COLORS_4, dtype=np.float32)
    else:
        palette = np.array(ORGAN_COLORS_17, dtype=np.float32)

    for c in range(num_classes):
        mask = (scribble == c)
        if mask.any():
            color = palette[c % len(palette)]
            result[mask] = color

    return result.astype(np.uint8)


def generate_comparison_figure(
    image: np.ndarray,
    gt_label: np.ndarray,
    scribble: np.ndarray,
    predictions: dict,
    num_classes: int = 17,
    alpha: float = 0.5,
    save_path: str = None,
    dpi: int = 300,
) -> np.ndarray:
    """Generate a multi-method comparison figure for paper.

    Columns: Input | GT | Scribble | Method1 | Method2 | ...

    Args:
        image: Input image [H, W].
        gt_label: Ground truth [H, W].
        scribble: Scribble annotation [H, W].
        predictions: Dict of {method_name: pred_label [H, W]}.
        num_classes: Number of classes.
        alpha: Overlay transparency.
        save_path: Save path (should be .png).
        dpi: Output DPI.

    Returns:
        Figure as numpy array.
    """
    n_methods = len(predictions)
    n_cols = 3 + n_methods
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.2))

    img_disp = _normalize_for_display(image)

    axes[0].imshow(img_disp, cmap='gray')
    axes[0].set_title('Input', fontsize=10, fontweight='bold')
    axes[0].axis('off')

    gt_color = label_to_color(gt_label, num_classes)
    axes[1].imshow(_overlay(img_disp, gt_color, alpha))
    axes[1].set_title('Ground Truth', fontsize=10, fontweight='bold')
    axes[1].axis('off')

    scrib_vis = _visualize_scribble(img_disp, scribble, num_classes)
    axes[2].imshow(scrib_vis)
    axes[2].set_title('Scribble', fontsize=10, fontweight='bold')
    axes[2].axis('off')

    for i, (mname, pred) in enumerate(predictions.items()):
        pred_color = label_to_color(pred, num_classes)
        axes[3 + i].imshow(_overlay(img_disp, pred_color, alpha))
        axes[3 + i].set_title(mname, fontsize=10, fontweight='bold')
        axes[3 + i].axis('off')

    plt.tight_layout(pad=0.5)

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    if hasattr(fig.canvas, "tostring_rgb"):
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    else:
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        buf = rgba[..., :3]
    plt.close(fig)
    return buf


if __name__ == '__main__':
    import argparse
    import os
    import sys
    import torch
    import yaml

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from models.ua_mambaseg import UAMambaSeg
    from models.baselines.unet import UNet
    from data.dataset import build_dataset

    parser = argparse.ArgumentParser(description='Generate comparison figures')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--cases', type=str, default='10,25,40',
                        help='Comma-separated slice indices to visualize')
    parser.add_argument('--output', type=str, default='figures')
    parser.add_argument('--checkpoints', type=str, nargs='+', default=[],
                        help='Pairs of method_name:checkpoint_path')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    nc = cfg['model']['num_classes']

    models_dict = {}
    for ckpt_spec in args.checkpoints:
        name, path = ckpt_spec.split(':', 1)
        ckpt_data = torch.load(path, map_location=device)
        mname = ckpt_data.get('model_name', 'ua_mambaseg')

        if mname in ('unet_fullsup', 'unet_parce'):
            m = UNet(in_channels=1, num_classes=nc, channels=cfg['model']['encoder_channels'])
        else:
            m = UAMambaSeg(
                in_channels=1, num_classes=nc,
                encoder_channels=cfg['model']['encoder_channels'],
                dual_branch=False, use_uem=False, use_alp=False,
            )
        m.load_state_dict(ckpt_data['model_state_dict'], strict=False)
        m = m.to(device).eval()
        models_dict[name] = m

    test_ds = build_dataset(args.config, split='test')
    cases = [int(c.strip()) for c in args.cases.split(',')]

    os.makedirs(args.output, exist_ok=True)

    for idx in cases:
        if idx >= len(test_ds):
            print(f"Skipping index {idx} (dataset has {len(test_ds)} samples)")
            continue

        sample = test_ds[idx]
        img = sample['image'][0].numpy()
        gt = sample['label'].numpy()
        scrib = sample['scribble'].numpy()

        preds = {}
        for mname_key, m in models_dict.items():
            x = sample['image'].unsqueeze(0).to(device)
            with torch.no_grad():
                p = m.inference(x)[0].cpu().numpy()
            preds[mname_key] = p

        sp = os.path.join(args.output, f'comparison_case_{idx:04d}.png')
        generate_comparison_figure(
            image=img, gt_label=gt, scribble=scrib,
            predictions=preds, num_classes=nc,
            save_path=sp, dpi=args.dpi,
        )
        print(f"Saved: {sp}")

    print(f"Done. {len(cases)} figures saved to {args.output}")

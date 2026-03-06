"""
Gradio demo for UA-MambaSeg interactive segmentation.

Provides a web interface to upload medical images and visualize
segmentation results with uncertainty maps.

Usage:
    python demo_gradio.py --config configs/word.yaml \
                          --checkpoint checkpoints/word/best_model.pth
"""

import argparse
import numpy as np
import torch
import cv2
import yaml

import gradio as gr

from models.ua_mambaseg import UAMambaSeg
from utils.visualize import label_to_color, ORGAN_COLORS_17, ACDC_COLORS_4


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


class SegmentationPredictor:
    """Wrapper for model loading and inference in Gradio."""

    def __init__(self, config_path, checkpoint_path):
        self.cfg = load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model_cfg = self.cfg['model']
        self.num_classes = model_cfg['num_classes']
        self.input_size = tuple(model_cfg.get('input_size', [256, 256]))

        self.model = UAMambaSeg(
            in_channels=1,
            num_classes=self.num_classes,
            encoder_channels=model_cfg['encoder_channels'],
            dual_branch=True,
            use_uem=True,
        )

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, image):
        """Run segmentation on uploaded image.

        Args:
            image: numpy array from Gradio (HWC uint8 or HW grayscale).

        Returns:
            Tuple of (overlay_image, uncertainty_heatmap).
        """
        if image is None:
            return None, None

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        h_orig, w_orig = gray.shape
        img = gray.astype(np.float32)
        mean, std = img.mean(), img.std() + 1e-8
        img = (img - mean) / std
        img = cv2.resize(img, (self.input_size[1], self.input_size[0]),
                         interpolation=cv2.INTER_LINEAR)

        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)

        # Prediction
        pred = output['pred_h'].argmax(dim=1)[0].cpu().numpy()
        pred = cv2.resize(pred.astype(np.uint8), (w_orig, h_orig),
                          interpolation=cv2.INTER_NEAREST)

        # Color overlay
        color = label_to_color(pred, self.num_classes)
        if image.ndim == 3:
            base = image
        else:
            base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        mask = (pred > 0)
        overlay = base.copy()
        overlay[mask] = (0.5 * base[mask].astype(float) +
                         0.5 * color[mask].astype(float)).astype(np.uint8)

        # Uncertainty map
        uncertainty_map = None
        if 'uncertainty' in output:
            unc = output['uncertainty'][0].cpu().numpy()
            unc = cv2.resize(unc, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
            unc_colored = (plt_colormap(unc) * 255).astype(np.uint8)
            uncertainty_map = unc_colored

        return overlay, uncertainty_map


def plt_colormap(data, cmap_name='hot'):
    """Apply matplotlib colormap to single-channel data."""
    import matplotlib.pyplot as plt
    cm = plt.get_cmap(cmap_name)
    colored = cm(data)[:, :, :3]
    return colored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/word.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args()

    predictor = SegmentationPredictor(args.config, args.checkpoint)

    def process(image):
        overlay, uncertainty = predictor.predict(image)
        return overlay, uncertainty

    with gr.Blocks(title="UA-MambaSeg Demo") as demo:
        gr.Markdown("# UA-MambaSeg: Medical Image Segmentation")
        gr.Markdown("Upload a medical image (CT/MRI slice) to get segmentation results.")

        with gr.Row():
            input_image = gr.Image(label="Input Image", type="numpy")
            output_seg = gr.Image(label="Segmentation Overlay")
            output_unc = gr.Image(label="Uncertainty Map")

        btn = gr.Button("Segment", variant="primary")
        btn.click(fn=process, inputs=input_image, outputs=[output_seg, output_unc])

        gr.Markdown(
            "**Note**: This model was trained with scribble annotations only. "
            "The uncertainty map shows regions where the model is less confident."
        )

    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == '__main__':
    main()

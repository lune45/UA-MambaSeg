"""
Evaluation script with LaTeX/CSV table export.

Usage:
    python evaluate.py --config configs/word.yaml --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth
    python evaluate.py --config configs/word.yaml --checkpoint path/to/best.pth --model unet_fullsup --export_table
"""

import os
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import pandas as pd

from models.ua_mambaseg import UAMambaSeg
from models.baselines.unet import UNet
from data.dataset import WORDDataset, WORDDatasetH5, ACDCDataset
from data.augmentation import get_val_transforms
from utils.metrics import (compute_dice, compute_hd95, compute_asd, compute_nsd,
                            count_parameters, measure_fps, compute_flops)
from utils.visualize import visualize_segmentation


WORD_CLASS_NAMES = [
    'background', 'liver', 'spleen', 'left_kidney', 'right_kidney',
    'stomach', 'gallbladder', 'esophagus', 'pancreas', 'duodenum',
    'colon', 'intestine', 'adrenal', 'rectum', 'bladder',
    'head_of_femur_L', 'head_of_femur_R',
]
ACDC_CLASS_NAMES = ['background', 'RV', 'MYO', 'LV']


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def build_model_for_eval(cfg, model_name='ua_mambaseg', ablation_cfg=None):
    mc = cfg['model']
    ch = mc['encoder_channels']
    nc = mc['num_classes']

    if model_name in ('unet_fullsup', 'unet_parce'):
        return UNet(in_channels=1, num_classes=nc, channels=ch)

    if model_name == 'vmamba_fullsup':
        return UAMambaSeg(
            in_channels=1, num_classes=nc, encoder_channels=ch,
            drop_rate=0.0, dual_branch=False, use_uem=False, use_alp=False,
        )

    kwargs = dict(
        in_channels=1, num_classes=nc, encoder_channels=ch,
        drop_rate=0.0,
        affinity_temperature=cfg['loss'].get('affinity_temperature', 0.1),
        ignore_index=cfg['data'].get('ignore_index', 255),
    )
    if ablation_cfg:
        kwargs['diverse_scan'] = ablation_cfg.get('diverse_scan', True)
        kwargs['use_uem'] = ablation_cfg.get('use_uem', True)
        kwargs['use_alp'] = ablation_cfg.get('use_alp', True)
        kwargs['dual_branch'] = ablation_cfg.get('dual_branch', True)

    return UAMambaSeg(**kwargs)


def build_test_dataset(cfg):
    dc = cfg['data']
    mc = cfg['model']
    input_size = mc.get('input_size', [256, 256])
    tf = get_val_transforms({
        'input_size': input_size,
        'augmentation': cfg.get('augmentation', {}),
    })
    if dc['dataset'] == 'WORD':
        dr = dc['data_root']
        h5_dir = os.path.join(dr, 'processed_h5', 'val')
        if os.path.isdir(h5_dir):
            return WORDDatasetH5(
                data_root=dr, split='val',
                num_classes=mc['num_classes'], transform=tf,
                ignore_index=dc.get('ignore_index', 255),
            )
        return WORDDataset(
            data_root=dr, split='val',
            num_classes=mc['num_classes'], transform=tf,
            ignore_index=dc.get('ignore_index', 255),
            crop_size=tuple(input_size),
        )
    elif dc['dataset'] == 'ACDC':
        return ACDCDataset(
            data_root=dc['data_root'], split='test',
            num_classes=mc['num_classes'], transform=tf,
            ignore_index=dc.get('ignore_index', 255),
        )
    raise ValueError(f"Unknown dataset: {dc['dataset']}")


def tta_inference(model, images):
    """TTA: original + hflip + vflip + hvflip, then average probs."""
    probs = model.inference_probs(images)

    x_h = torch.flip(images, dims=[-1])
    probs += torch.flip(model.inference_probs(x_h), dims=[-1])

    x_v = torch.flip(images, dims=[-2])
    probs += torch.flip(model.inference_probs(x_v), dims=[-2])

    x_hv = torch.flip(images, dims=[-2, -1])
    probs += torch.flip(model.inference_probs(x_hv), dims=[-2, -1])

    return (probs / 4.0).argmax(dim=1)


def evaluate(model, test_loader, num_classes, device, class_names=None, use_tta=False):
    model.eval()
    all_dice = {c: [] for c in range(1, num_classes)}
    all_hd95 = {c: [] for c in range(1, num_classes)}
    all_asd = {c: [] for c in range(1, num_classes)}
    all_nsd = {c: [] for c in range(1, num_classes)}

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            images = batch['image'].to(device)
            labels = batch['label'].numpy()
            if use_tta:
                pred = tta_inference(model, images).cpu().numpy()
            else:
                pred = model.inference(images).cpu().numpy()

            for b in range(pred.shape[0]):
                for c in range(1, num_classes):
                    tc = (labels[b] == c)
                    if tc.sum() == 0:
                        continue
                    pc = (pred[b] == c)
                    all_dice[c].append(compute_dice(pc, tc))
                    if pc.sum() > 0:
                        all_hd95[c].append(compute_hd95(pc, tc))
                        all_asd[c].append(compute_asd(pc, tc))
                        all_nsd[c].append(compute_nsd(pc, tc, tolerance_mm=2.0))

    if class_names is None:
        class_names = [f'class_{i}' for i in range(num_classes)]

    results = {}
    dice_m, hd95_m, asd_m, nsd_m = [], [], [], []
    for c in range(1, num_classes):
        name = class_names[c] if c < len(class_names) else f'class_{c}'
        d = np.mean(all_dice[c]) if all_dice[c] else 0.0
        h = np.mean(all_hd95[c]) if all_hd95[c] else np.inf
        a = np.mean(all_asd[c]) if all_asd[c] else np.inf
        n = np.mean(all_nsd[c]) if all_nsd[c] else 0.0
        results[name] = {'dice': d, 'hd95': h, 'asd': a, 'nsd': n}
        dice_m.append(d)
        nsd_m.append(n)
        if not np.isinf(h): hd95_m.append(h)
        if not np.isinf(a): asd_m.append(a)

    results['mean'] = {
        'dice': float(np.mean(dice_m)) if dice_m else 0.0,
        'hd95': float(np.mean(hd95_m)) if hd95_m else np.inf,
        'asd': float(np.mean(asd_m)) if asd_m else np.inf,
        'nsd': float(np.mean(nsd_m)) if nsd_m else 0.0,
    }
    return results


def export_latex_table(all_results: dict, output_dir: str, class_names: list):
    """Generate LaTeX table and CSV from results of multiple methods.

    Args:
        all_results: {method_name: {class: {dice, hd95, asd}, 'mean': {...}, 'model_info': {...}}}
        output_dir: Where to save the files.
        class_names: Class names (excluding background).
    """
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for method, res in all_results.items():
        row = {'Method': method}
        info = res.get('model_info', {})
        row['Params(M)'] = f"{info.get('params_M', 0):.2f}"
        row['FLOPs(G)'] = f"{info.get('flops_G', 0):.2f}"
        row['FPS'] = f"{info.get('fps', 0):.1f}"

        for c_name in class_names[1:]:
            if c_name in res:
                row[f'{c_name}_Dice'] = f"{res[c_name]['dice']*100:.1f}"
            else:
                row[f'{c_name}_Dice'] = '-'

        m = res.get('mean', {})
        row['Mean_Dice'] = f"{m.get('dice', 0)*100:.1f}"
        row['Mean_HD95'] = f"{m.get('hd95', 0):.2f}" if not np.isinf(m.get('hd95', np.inf)) else '-'
        row['Mean_ASD'] = f"{m.get('asd', 0):.2f}" if not np.isinf(m.get('asd', np.inf)) else '-'
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, 'results_table.csv')
    df.to_csv(csv_path, index=False)
    print(f"CSV saved: {csv_path}")

    # LaTeX
    organ_cols = [c for c in df.columns if c.endswith('_Dice') and c != 'Mean_Dice']
    latex_lines = []
    latex_lines.append(r'\begin{table*}[htbp]')
    latex_lines.append(r'\centering')
    latex_lines.append(r'\caption{Comparison of segmentation methods on the test set.}')
    latex_lines.append(r'\label{tab:main_results}')
    latex_lines.append(r'\resizebox{\textwidth}{!}{')

    header_cols = ['Method', 'Params(M)', 'FLOPs(G)', 'Mean Dice(\\%)', 'Mean HD95', 'Mean ASD', 'FPS']
    latex_lines.append(r'\begin{tabular}{l' + 'c' * (len(header_cols) - 1) + '}')
    latex_lines.append(r'\toprule')
    latex_lines.append(' & '.join(header_cols) + r' \\')
    latex_lines.append(r'\midrule')

    for _, row in df.iterrows():
        vals = [
            row['Method'], row['Params(M)'], row['FLOPs(G)'],
            row['Mean_Dice'], row['Mean_HD95'], row['Mean_ASD'], row['FPS'],
        ]
        latex_lines.append(' & '.join(str(v) for v in vals) + r' \\')

    latex_lines.append(r'\bottomrule')
    latex_lines.append(r'\end{tabular}}')
    latex_lines.append(r'\end{table*}')

    tex_path = os.path.join(output_dir, 'results_table.tex')
    with open(tex_path, 'w') as f:
        f.write('\n'.join(latex_lines))
    print(f"LaTeX saved: {tex_path}")

    # Per-organ Dice table
    if organ_cols:
        organ_lines = []
        organ_lines.append(r'\begin{table*}[htbp]')
        organ_lines.append(r'\centering')
        organ_lines.append(r'\caption{Per-organ Dice scores (\%).}')
        organ_lines.append(r'\label{tab:per_organ_dice}')
        organ_lines.append(r'\resizebox{\textwidth}{!}{')

        short_names = [c.replace('_Dice', '') for c in organ_cols]
        organ_lines.append(r'\begin{tabular}{l' + 'c' * (len(short_names) + 1) + '}')
        organ_lines.append(r'\toprule')
        organ_lines.append('Method & ' + ' & '.join(short_names) + r' & Mean \\')
        organ_lines.append(r'\midrule')

        for _, row in df.iterrows():
            vals = [row['Method']] + [row[c] for c in organ_cols] + [row['Mean_Dice']]
            organ_lines.append(' & '.join(str(v) for v in vals) + r' \\')

        organ_lines.append(r'\bottomrule')
        organ_lines.append(r'\end{tabular}}')
        organ_lines.append(r'\end{table*}')

        organ_path = os.path.join(output_dir, 'per_organ_dice.tex')
        with open(organ_path, 'w') as f:
            f.write('\n'.join(organ_lines))
        print(f"Per-organ LaTeX saved: {organ_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate UA-MambaSeg / baselines')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--model', type=str, default=None,
                        help='Model name. Auto-detected from checkpoint if not given.')
    parser.add_argument('--ablation', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--save_predictions', action='store_true')
    parser.add_argument('--save_vis', action='store_true')
    parser.add_argument('--num_vis', type=int, default=20)
    parser.add_argument('--export_table', action='store_true',
                        help='Export LaTeX/CSV table (requires prior results in output_dir)')
    parser.add_argument('--tta', action='store_true',
                        help='Enable test-time augmentation')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    if args.gpu >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Detect model name from checkpoint or args
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = args.model or ckpt.get('model_name', 'ua_mambaseg')

    abl_cfg = None
    if args.ablation:
        abl_path = os.path.join(os.path.dirname(args.config), 'ablation.yaml')
        with open(abl_path, 'r') as f:
            abl_all = yaml.safe_load(f)
        from train import ABLATION_ALIASES
        abl_key = ABLATION_ALIASES.get(args.ablation, args.ablation)
        abl_cfg = abl_all['ablation'].get(abl_key, {})

    model = build_model_for_eval(cfg, model_name, abl_cfg)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    nc = cfg['model']['num_classes']
    ds_name = cfg['data']['dataset']
    class_names = WORD_CLASS_NAMES if ds_name == 'WORD' else ACDC_CLASS_NAMES

    n_params = count_parameters(model)
    flops = compute_flops(model, input_size=(1, 1, 256, 256), device=str(device))
    print(f"Model: {model_name} | Params: {n_params:.2f}M | FLOPs: {flops:.2f}G")

    try:
        fps = measure_fps(model, input_size=(1, 1, 256, 256), device=str(device))
        print(f"FPS: {fps:.1f}")
    except Exception:
        fps = -1

    test_ds = build_test_dataset(cfg)
    print(f"Test samples: {len(test_ds)}")
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             num_workers=cfg['training'].get('num_workers', 4), pin_memory=True)

    if args.tta:
        print("TTA enabled (original + hflip + vflip + hvflip, avg probs)")
    results = evaluate(model, test_loader, nc, device, class_names, use_tta=args.tta)
    results['model_info'] = {'params_M': n_params, 'flops_G': flops, 'fps': fps, 'checkpoint': args.checkpoint}

    # Print
    print(f"\n{'='*64}")
    print(f"Results: {model_name} on {ds_name}")
    print(f"{'='*64}")
    print(f"{'Class':<20} {'Dice':>8} {'NSD':>8} {'HD95':>8} {'ASD':>8}")
    print('-' * 56)
    for c in range(1, nc):
        name = class_names[c] if c < len(class_names) else f'class_{c}'
        if name in results:
            r = results[name]
            d = f"{r['dice']*100:.1f}%"
            n = f"{r['nsd']*100:.1f}%"
            h = f"{r['hd95']:.2f}" if not np.isinf(r['hd95']) else '-'
            a = f"{r['asd']:.2f}" if not np.isinf(r['asd']) else '-'
            print(f"{name:<20} {d:>8} {n:>8} {h:>8} {a:>8}")
    print('-' * 56)
    m = results['mean']
    md = f"{m['dice']*100:.1f}%"
    mn = f"{m['nsd']*100:.1f}%"
    mh = f"{m['hd95']:.2f}" if not np.isinf(m['hd95']) else '-'
    ma = f"{m['asd']:.2f}" if not np.isinf(m['asd']) else '-'
    print(f"{'Mean':<20} {md:>8} {mn:>8} {mh:>8} {ma:>8}")
    print(f"\nParams: {n_params:.2f}M | FLOPs: {flops:.2f}G | FPS: {fps:.1f}")

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    result_path = os.path.join(args.output_dir, f'{model_name}_results.json')
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved: {result_path}")

    # Export combined table
    if args.export_table:
        all_results = {}
        for jf in sorted(os.listdir(args.output_dir)):
            if jf.endswith('_results.json'):
                mname = jf.replace('_results.json', '')
                with open(os.path.join(args.output_dir, jf), 'r') as f:
                    all_results[mname] = json.load(f)
        if all_results:
            export_latex_table(all_results, args.output_dir, class_names)

    # Visualizations
    if args.save_vis:
        vis_dir = os.path.join(args.output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        vis_count = 0
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if vis_count >= args.num_vis:
                    break
                images = batch['image'].to(device)
                labels = batch['label'].numpy()[0]
                pred = model.inference(images).cpu().numpy()[0]

                if labels.max() == 0 and pred.max() == 0:
                    continue
                img = batch['image'].numpy()[0, 0]
                visualize_segmentation(
                    image=img, gt_label=labels, pred_label=pred,
                    num_classes=nc,
                    save_path=os.path.join(vis_dir, f'vis_{vis_count:04d}.png'),
                )
                vis_count += 1
        print(f"Saved {vis_count} visualizations to: {vis_dir}")


if __name__ == '__main__':
    main()

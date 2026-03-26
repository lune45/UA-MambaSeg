"""
Unified training script for UA-MambaSeg and all baselines.

Supported models (--model):
    ua_mambaseg     : Full UA-MambaSeg (default)
    unet_fullsup    : U-Net with full supervision (upper bound)
    unet_parce      : U-Net with partial CE on scribble (lower bound)
    vmamba_fullsup  : Single-branch VMamba U-Net with full supervision

Ablation experiments (--ablation):
    full / abl_1 / abl_2 / abl_3 / abl_4 / abl_5
    same_scan / no_uem / no_alp / no_rampup / single_branch

Usage:
    python train.py --config configs/word.yaml
    python train.py --config configs/word.yaml --model unet_fullsup
    python train.py --config configs/word.yaml --ablation abl_1
"""

import os
import argparse
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import yaml

from models.ua_mambaseg import UAMambaSeg
from models.baselines.unet import UNet
from data.dataset import WORDDataset, WORDDatasetH5, ACDCDataset
from data.augmentation import get_train_transforms, get_val_transforms
from losses.total_loss import TotalLoss
from losses.partial_ce import PartialCrossEntropyLoss
from utils.metrics import compute_dice
from utils.logger import TBLogger


ABLATION_ALIASES = {
    'same_scan': 'abl_1',
    'no_uem': 'abl_2',
    'no_alp': 'abl_3',
    'no_rampup': 'abl_4',
    'single_branch': 'abl_5',
    'none': 'full',
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_ablation_config(ablation_path: str, ablation_name: str) -> dict:
    name = ABLATION_ALIASES.get(ablation_name, ablation_name)
    with open(ablation_path, 'r') as f:
        abl_cfg = yaml.safe_load(f)
    return abl_cfg['ablation'].get(name, {})


def build_model(cfg: dict, model_name: str, abl_cfg: dict = None):
    """Build model by name.

    Returns:
        (model, supervision_mode) where supervision_mode is 'full' or 'scribble'.
    """
    mc = cfg['model']
    channels = mc['encoder_channels']
    nc = mc['num_classes']

    if model_name == 'unet_fullsup':
        return UNet(in_channels=1, num_classes=nc, channels=channels), 'full'

    if model_name == 'unet_parce':
        return UNet(in_channels=1, num_classes=nc, channels=channels), 'scribble'

    if model_name == 'vmamba_fullsup':
        model = UAMambaSeg(
            in_channels=1, num_classes=nc, encoder_channels=channels,
            drop_rate=mc.get('drop_rate', 0.1),
            dual_branch=False, use_uem=False, use_alp=False,
        )
        return model, 'full'

    # Default: ua_mambaseg
    kwargs = dict(
        in_channels=1, num_classes=nc, encoder_channels=channels,
        drop_rate=mc.get('drop_rate', 0.1),
        affinity_temperature=cfg['loss'].get('affinity_temperature', 0.1),
        ignore_index=cfg['data'].get('ignore_index', 255),
    )
    if abl_cfg:
        kwargs['diverse_scan'] = abl_cfg.get('diverse_scan', True)
        kwargs['use_uem'] = abl_cfg.get('use_uem', True)
        kwargs['use_alp'] = abl_cfg.get('use_alp', True)
        kwargs['dual_branch'] = abl_cfg.get('dual_branch', True)

    return UAMambaSeg(**kwargs), 'scribble'


def build_datasets(cfg: dict):
    data_cfg = cfg['data']
    model_cfg = cfg['model']
    input_size = model_cfg.get('input_size', [256, 256])

    train_tf = get_train_transforms({
        'input_size': input_size,
        'augmentation': cfg.get('augmentation', {}),
    })
    val_tf = get_val_transforms({
        'input_size': input_size,
        'augmentation': cfg.get('augmentation', {}),
    })

    if data_cfg['dataset'] == 'WORD':
        dr = data_cfg['data_root']
        h5_train = os.path.join(dr, 'processed_h5', 'train')
        if os.path.isdir(h5_train):
            kw = dict(
                data_root=dr,
                num_classes=model_cfg['num_classes'],
                ignore_index=data_cfg.get('ignore_index', 255),
            )
            train_ds = WORDDatasetH5(split='train', transform=train_tf, **kw)
            val_ds = WORDDatasetH5(split='val', transform=val_tf, **kw)
        else:
            kw = dict(
                data_root=dr,
                num_classes=model_cfg['num_classes'],
                ignore_index=data_cfg.get('ignore_index', 255),
                use_official_scribble=data_cfg.get('use_official_scribble', True),
                crop_size=tuple(input_size),
            )
            train_ds = WORDDataset(split='train', transform=train_tf, **kw)
            val_ds = WORDDataset(split='val', transform=val_tf, **kw)
    elif data_cfg['dataset'] == 'ACDC':
        kw = dict(
            data_root=data_cfg['data_root'],
            num_classes=model_cfg['num_classes'],
            ignore_index=data_cfg.get('ignore_index', 255),
        )
        train_ds = ACDCDataset(split='train', transform=train_tf, **kw)
        val_ds = ACDCDataset(split='val', transform=val_tf, **kw)
    else:
        raise ValueError(f"Unknown dataset: {data_cfg['dataset']}")

    return train_ds, val_ds


def build_optimizer_scheduler(model, cfg):
    tc = cfg['training']
    optimizer = AdamW(model.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])

    warmup = tc.get('warmup_epochs', 10)
    total = tc['total_epochs']

    sched = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup),
            CosineAnnealingLR(optimizer, T_max=total - warmup, eta_min=1e-6),
        ],
        milestones=[warmup],
    )
    return optimizer, sched


def validate(model, loader, num_classes, device):
    model.eval()
    dice_sum, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            labels = batch['label']

            pred = model.inference(images).cpu().numpy()
            labels = labels.numpy()

            for b in range(pred.shape[0]):
                dices = []
                for c in range(1, num_classes):
                    tc = (labels[b] == c)
                    if tc.sum() > 0:
                        pc = (pred[b] == c)
                        dices.append(2.0 * (pc & tc).sum() / (pc.sum() + tc.sum() + 1e-8))
                if dices:
                    dice_sum += np.mean(dices)
                    count += 1
    return dice_sum / max(count, 1)


def train_one_epoch_scribble(model, loader, criterion, optimizer, epoch, device,
                             logger, global_step, scaler=None, accum_steps=1):
    """Train with scribble supervision (UA-MambaSeg / U-Net partial CE)."""
    model.train()
    total_loss = 0.0
    loss_comp = {}
    use_amp = scaler is not None

    optimizer.zero_grad()
    _printed_pixel_range = False
    for step_idx, batch in enumerate(loader):
        images = batch['image'].to(device)
        scribble = batch['scribble'].to(device)

        # Print pixel value range for first batch of first epoch of this run
        if not _printed_pixel_range and step_idx == 0:
            mn, mx, mu = images.min().item(), images.max().item(), images.mean().item()
            print(f"[PixelRange E{epoch+1}] min={mn:.3f} max={mx:.3f} mean={mu:.3f} "
                  f"(expected ≈ -3~3 for volume Z-score only)")
            _printed_pixel_range = True

        with torch.amp.autocast('cuda', enabled=use_amp):
            output = model(images, scribble=scribble)
            loss, ld = criterion(output, scribble, epoch)
            loss = loss / accum_steps  # scale for accumulation

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Only update weights every accum_steps batches
        if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(loader):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        scaled_loss = loss.item() * accum_steps  # restore unscaled value for logging
        total_loss += scaled_loss
        for k, v in ld.items():
            loss_comp[k] = loss_comp.get(k, 0.0) + v

        # Track branch prediction divergence
        if 'prob_d' in output:
            with torch.no_grad():
                div = (output['prob_h'] - output['prob_d']).abs().mean().item()
                ld['divergence'] = div
                loss_comp['divergence'] = loss_comp.get('divergence', 0.0) + div

        logger.log_loss(ld, global_step, prefix='train')

    n = len(loader)
    return total_loss / max(n, 1), {k: v / max(n, 1) for k, v in loss_comp.items()}, global_step


def train_one_epoch_fullsup(model, loader, ce_loss, optimizer, epoch, device,
                            logger, global_step, scaler=None, accum_steps=1):
    """Train with full supervision (standard CE on all pixels)."""
    model.train()
    total_loss = 0.0
    use_amp = scaler is not None

    optimizer.zero_grad()
    for step_idx, batch in enumerate(loader):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        with torch.amp.autocast('cuda', enabled=use_amp):
            output = model(images)
            pred = output['pred_h']
            loss = ce_loss(pred, labels) / accum_steps

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(loader):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        scaled_loss = loss.item() * accum_steps
        total_loss += scaled_loss
        logger.log_scalar('train/L_ce', scaled_loss, global_step)

    n = len(loader)
    return total_loss / max(n, 1), {'L_ce': total_loss / max(n, 1)}, global_step


def _debug_alp_uem(model, loader, device, epoch):
    """Print diagnostic stats for UEM/ALP/L_pseudo every 10 epochs."""
    was_training = model.training
    model.train()
    conf_means, conf_stds = [], []
    dice_diffs, weight_ratios = [], []
    max_batches = 5

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break

            images = batch['image'].to(device)
            scribble = batch['scribble'].to(device)
            output = model(images, scribble=scribble)

            confidence = output.get('confidence')
            if confidence is not None:
                conf_means.append(confidence.mean().item())
                conf_stds.append(confidence.std().item())

            p_mean = output.get('p_mean')
            pseudo = output.get('pseudo_labels')
            if p_mean is not None and pseudo is not None:
                pred_hard = p_mean.argmax(dim=1)
                pseudo_hard = pseudo.argmax(dim=1)
                num_classes = p_mean.shape[1]
                dices = []
                for c in range(1, num_classes):
                    pm = (pred_hard == c)
                    ps = (pseudo_hard == c)
                    den = pm.sum().float() + ps.sum().float()
                    if den > 0:
                        dices.append((2.0 * (pm & ps).sum().float() / (den + 1e-8)).item())
                if dices:
                    dice_diffs.append(float(np.mean(dices)))

            if confidence is not None:
                weight_ratios.append((confidence > 0.5).float().mean().item())

    if was_training:
        model.train()
    else:
        model.eval()

    if conf_means:
        print(f"  [Debug E{epoch+1}] UEM confidence mean/std: "
              f"{np.mean(conf_means):.4f}/{np.mean(conf_stds):.4f}")
    if dice_diffs:
        print(f"  [Debug E{epoch+1}] ALP refined-vs-model Dice: {np.mean(dice_diffs):.4f}")
    if weight_ratios:
        print(f"  [Debug E{epoch+1}] L_pseudo effective pixels (weight>0.5): {np.mean(weight_ratios):.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train UA-MambaSeg / baselines')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--model', type=str, default='ua_mambaseg',
                        choices=['ua_mambaseg', 'unet_fullsup', 'unet_parce', 'vmamba_fullsup'])
    parser.add_argument('--ablation', type=str, default=None,
                        help='Ablation name: full/abl_1-5 or same_scan/no_uem/no_alp/no_rampup/single_branch')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--suffix', type=str, default='')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--verify_epochs', type=int, default=None,
                        help='Run only N epochs for verification (overrides config total_epochs)')
    args = parser.parse_args()

    if args.gpu >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    cfg = load_config(args.config)
    set_seed(args.seed)

    abl_cfg = None
    if args.ablation and args.ablation != 'none':
        abl_path = os.path.join(os.path.dirname(args.config), 'ablation.yaml')
        abl_cfg = load_ablation_config(abl_path, args.ablation)
        print(f"Ablation [{args.ablation}]: {abl_cfg}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model, sup_mode = build_model(cfg, args.model, abl_cfg)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {args.model} | Params: {n_params:.2f}M | Supervision: {sup_mode}")

    # Build datasets
    train_ds, val_ds = build_datasets(cfg)
    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")

    tc = cfg['training']
    train_loader = DataLoader(
        train_ds, batch_size=tc['batch_size'], shuffle=True,
        num_workers=tc.get('num_workers', 4), pin_memory=tc.get('pin_memory', True),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tc['batch_size'], shuffle=False,
        num_workers=tc.get('num_workers', 4), pin_memory=True,
    )

    # Loss
    if sup_mode == 'full':
        ce_loss = nn.CrossEntropyLoss().to(device)
        criterion = None
    else:
        ce_loss = None
        loss_cfg = cfg['loss'].copy()
        if abl_cfg and 'rampup_epochs' in abl_cfg:
            loss_cfg['rampup_epochs'] = abl_cfg['rampup_epochs']
        # Class weights: up-weight small/hard organs based on Dice analysis
        # WORD class indices: 0=bg,1=liver,2=spleen,3=L_kidney,4=R_kidney,
        # 5=stomach,6=gallbladder,7=esophagus,8=pancreas,9=duodenum,
        # 10=colon,11=intestine,12=adrenal,13=rectum,14=bladder,15-16=femur
        num_cls = cfg['model']['num_classes']
        cw = torch.ones(num_cls)
        cw[7]  = 10.0  # esophagus  (Dice 11.8%)
        cw[12] = 8.0   # adrenal    (Dice 1.4%)
        cw[6]  = 3.0   # gallbladder (Dice 60.3%)
        cw[8]  = 2.5   # pancreas   (Dice 64.5%)
        cw[9]  = 2.0   # duodenum   (Dice 54.0%)

        criterion = TotalLoss(
            num_classes=num_cls,
            ignore_index=cfg['data'].get('ignore_index', 255),
            lambda_pseudo_max=loss_cfg.get('lambda_pseudo_max', 0.5),
            lambda_consist=loss_cfg.get('lambda_consist', 0.5),
            rampup_epochs=loss_cfg.get('rampup_epochs', 50),
            confidence_threshold=loss_cfg.get('confidence_threshold', 0.65),
            consist_low=loss_cfg.get('consist_low', 0.2),
            consist_high=loss_cfg.get('consist_high', 0.8),
            class_weights=cw,
            pseudo_conf_low=loss_cfg.get('pseudo_conf_low', 0.6),
            pseudo_conf_high=loss_cfg.get('pseudo_conf_high', 0.8),
            pseudo_soft_weight=loss_cfg.get('pseudo_soft_weight', 0.5),
        )

    optimizer, scheduler = build_optimizer_scheduler(model, cfg)

    # AMP scaler
    use_amp = tc.get('amp', False)
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if use_amp:
        print("AMP (mixed precision) enabled")

    accum_steps = tc.get('gradient_accumulation_steps', 1)
    if accum_steps > 1:
        print(f"Gradient accumulation: {accum_steps} steps (effective batch = {tc['batch_size'] * accum_steps})")

    # Experiment directory with readable timestamp naming
    exp_name = args.model
    if args.ablation and args.ablation != 'none':
        exp_name = f"ablation_{args.ablation}"
    exp_name += args.suffix
    exp_name = f"{datetime.now().strftime('%m%d_%H%M')}_{exp_name}"

    dataset_name = cfg['data']['dataset'].lower()
    ckpt_dir = os.path.join('experiments', dataset_name, exp_name, 'checkpoints')
    log_dir = os.path.join('experiments', dataset_name, exp_name, 'logs')
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = TBLogger(log_dir)

    # Resume
    start_epoch, best_dice, global_step = 0, 0.0, 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_dice = ckpt.get('best_dice', 0.0)
        global_step = ckpt.get('global_step', 0)
        print(f"Resumed from epoch {start_epoch}, best Dice: {best_dice:.4f}, "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    total_epochs = args.verify_epochs if args.verify_epochs is not None else tc['total_epochs']
    if args.verify_epochs is not None:
        print(f"[Verify mode] Running {total_epochs} epochs only")
    save_every = cfg['checkpoint'].get('save_every', 10)
    patience = cfg['checkpoint'].get('early_stopping_patience', 0)
    num_classes = cfg['model']['num_classes']
    no_improve = 0

    print(f"\n{'='*60}")
    print(f"Training {exp_name} for {total_epochs} epochs")
    if patience > 0:
        print(f"Early stopping patience: {patience} epochs")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()

        if sup_mode == 'full':
            avg_loss, lc, global_step = train_one_epoch_fullsup(
                model, train_loader, ce_loss, optimizer, epoch, device, logger, global_step, scaler,
                accum_steps=accum_steps)
        else:
            avg_loss, lc, global_step = train_one_epoch_scribble(
                model, train_loader, criterion, optimizer, epoch, device, logger, global_step, scaler,
                accum_steps=accum_steps)
            if (epoch + 1) % 10 == 0:
                _debug_alp_uem(model, train_loader, device, epoch)

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        logger.log_lr(lr, epoch)

        val_dice = validate(model, val_loader, num_classes, device)
        logger.log_scalar('val/mean_dice', val_dice, epoch)

        elapsed = time.time() - t0
        # Peak GPU memory (MB)
        peak_mem = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0
        lc_str = ' | '.join(f'{k}: {v:.4f}' for k, v in lc.items() if isinstance(v, float))
        print(f"[{epoch+1}/{total_epochs}] Loss: {avg_loss:.4f} | {lc_str} | "
              f"Dice: {val_dice:.4f} | LR: {lr:.2e} | GPU: {peak_mem:.0f}MB | {elapsed:.0f}s")

        if val_dice > best_dice:
            best_dice = val_dice
            no_improve = 0
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_dice': best_dice, 'global_step': global_step,
                'config': cfg, 'model_name': args.model,
            }, os.path.join(ckpt_dir, 'best_model.pth'))
            print(f"  -> Best model (Dice: {best_dice:.4f})")
        else:
            no_improve += 1

        if (epoch + 1) % save_every == 0:
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_dice': best_dice, 'global_step': global_step,
                'config': cfg, 'model_name': args.model,
            }, os.path.join(ckpt_dir, f'epoch_{epoch+1}.pth'))

        if patience > 0 and no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    torch.save({
        'epoch': total_epochs - 1, 'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_dice': best_dice, 'global_step': global_step,
        'config': cfg, 'model_name': args.model,
    }, os.path.join(ckpt_dir, 'final_model.pth'))

    logger.close()
    print(f"\nDone. Best Dice: {best_dice:.4f} | Saved to: {ckpt_dir}")


if __name__ == '__main__':
    main()
